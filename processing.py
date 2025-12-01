import cv2
import numpy as np
import pandas as pd
from typing import Dict, Tuple, List, Optional, Callable
from ultralytics import YOLO
from sqlalchemy.orm import Session
from models import DetectionEvent, CountSummary

COCO_CLASSES = {0: 'person', 1: 'bicycle', 2: 'car', 7: 'truck'}
TARGET_CLASS_IDS = [0, 1, 2, 7]

class LineCounter:
    def __init__(self, p1: Tuple[int, int], p2: Tuple[int, int]):
        self.p1 = np.array(p1, dtype=float)
        self.p2 = np.array(p2, dtype=float)
        self.prev_pos: Dict[int, np.ndarray] = {}
        self.counts: Dict[str, int] = {name: 0 for name in ['person','bicycle','car','truck']}

    def side(self, point: np.ndarray) -> float:
        # Signed distance side of line
        return np.cross(self.p2 - self.p1, point - self.p1)

    def update(self, track_id: int, cls_name: str, centroid: Tuple[float, float]):
        c = np.array(centroid, dtype=float)
        prev = self.prev_pos.get(track_id, None)
        if prev is None:
            self.prev_pos[track_id] = c
            return None
        s1 = self.side(prev)
        s2 = self.side(c)
        crossed = s1 * s2 < 0
        self.prev_pos[track_id] = c
        if crossed:
            self.counts[cls_name] += 1
            return True
        return False


def process_video(
    source_path: str,
    output_path: str,
    model_name: str,
    conf: float,
    db: Session,
    run_id: int,
    line_p1: Optional[Tuple[int, int]] = None,
    line_p2: Optional[Tuple[int, int]] = None,
    *,
    vid_stride: int = 1,
    max_det: int = 300,
    iou: float = 0.7,
    commit_every: int = 30,
    progress_cb: Optional[Callable[[int, int, Dict[str, int]], None]] = None,
) -> Tuple[str, str, Dict[str, int]]:
    """Run YOLOv8 + ByteTrack on a video, write annotated video and CSV, persist to DB.
    Returns (output_video_path, output_csv_path, counts_by_class)
    """
    model = YOLO(model_name)

    # Probe video for fps/size
    cap = cv2.VideoCapture(source_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {source_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.get(cv2.CAP_PROP_FRAME_COUNT) else 0
    cap.release()

    # Video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    # Tracking loop using stream results
    results_stream = model.track(
        source=source_path,
        stream=True,
        persist=True,
        tracker='bytetrack.yaml',
        conf=conf,
        classes=TARGET_CLASS_IDS,
        vid_stride=vid_stride,
        max_det=max_det,
        iou=iou,
        verbose=False,
    )

    # Counters and CSV rows
    line_counter = LineCounter(line_p1 or (0, height//2), line_p2 or (width, height//2))
    rows: List[Dict] = []
    frames_since_commit = 0

    frame_idx = -1
    for r in results_stream:
        frame_idx += 1
        im = r.orig_img
        if im is None:
            continue
        # Annotated frame
        annotated = r.plot()

        # Draw counting line
        cv2.line(annotated, tuple(line_counter.p1.astype(int)), tuple(line_counter.p2.astype(int)), (0,255,255), 2)

        boxes = r.boxes
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)
            ids = (boxes.id.cpu().numpy().astype(int) if boxes.id is not None else np.array([None]*len(boxes)))
            for (x1,y1,x2,y2), c, tid in zip(xyxy, clss, ids):
                if c not in TARGET_CLASS_IDS:
                    continue
                cls_name = COCO_CLASSES.get(int(c), str(c))
                cx = (x1 + x2) / 2.0
                cy = (y1 + y2) / 2.0
                crossed = None
                if tid is not None:
                    crossed = line_counter.update(int(tid), cls_name, (cx, cy))
                    if crossed:
                        cv2.circle(annotated, (int(cx), int(cy)), 6, (0,0,255), -1)
                # DB row
                rows.append({
                    'frame_index': frame_idx,
                    'cls_name': cls_name,
                    'track_id': int(tid) if tid is not None else None,
                    'x1': float(x1), 'y1': float(y1), 'x2': float(x2), 'y2': float(y2),
                })
                # Overlay counts
        y0 = 30
        for i, (k, v) in enumerate(line_counter.counts.items()):
            cv2.putText(annotated, f"{k}: {v}", (10, y0 + 25*i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (50,220,50), 2, cv2.LINE_AA)

        writer.write(annotated)

        # Persist detections in batches
        frames_since_commit += 1
        if frames_since_commit >= commit_every and rows:
            det_objs = [DetectionEvent(
                run_id=run_id,
                frame_index=row['frame_index'],
                cls_name=row['cls_name'],
                track_id=row['track_id'],
                x1=row['x1'], y1=row['y1'], x2=row['x2'], y2=row['y2']
            ) for row in rows]
            db.add_all(det_objs)
            db.commit()
            rows.clear()
            frames_since_commit = 0

        # Progress callback for UI
        if progress_cb is not None and (frame_idx % max(1, vid_stride)) == 0:
            try:
                progress_cb(frame_idx, total_frames, dict(line_counter.counts))
            except Exception:
                pass

    writer.release()

    # Flush remaining rows
    if rows:
        det_objs = [DetectionEvent(
            run_id=run_id,
            frame_index=row['frame_index'],
            cls_name=row['cls_name'],
            track_id=row['track_id'],
            x1=row['x1'], y1=row['y1'], x2=row['x2'], y2=row['y2']
        ) for row in rows]
        db.add_all(det_objs)
        db.commit()

    # Summaries
    for cls_name, total in line_counter.counts.items():
        db.add(CountSummary(run_id=run_id, cls_name=cls_name, total=int(total)))
    db.commit()

    # Export CSV
    # Re-query detections for the run
    dets = db.query(DetectionEvent).filter(DetectionEvent.run_id == run_id).all()
    df = pd.DataFrame([
        {
            'frame_index': d.frame_index,
            'cls_name': d.cls_name,
            'track_id': d.track_id,
            'x1': d.x1, 'y1': d.y1, 'x2': d.x2, 'y2': d.y2
        } for d in dets
    ])
    csv_path = output_path.rsplit('.', 1)[0] + '.csv'
    df.to_csv(csv_path, index=False)

    return output_path, csv_path, line_counter.counts
