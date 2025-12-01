import os
import streamlit as st
from ultralytics import YOLO
from sqlalchemy.orm import Session
from sqlalchemy import select
from db import Base, engine, SessionLocal
from models import User, Video, Run
from processing import process_video
from report import generate_report
import cv2

st.set_page_config(page_title="YOLOv8 Compteur", layout="wide")

# DB init
Base.metadata.create_all(bind=engine)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

st.title("Application de détection et comptage (YOLOv8)")

with st.sidebar:
    st.header("Paramètres")
    model_name = st.selectbox("Modèle YOLOv8", ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt"], index=0)
    conf = st.slider("Seuil de confiance", 0.1, 0.9, 0.5, 0.05)
    st.markdown("Classes: person, bicycle, car, truck")
    p1 = st.text_input("Ligne - Point 1 (x,y)", value="0,200")
    p2 = st.text_input("Ligne - Point 2 (x,y)", value="640,200")
    fast_mode = st.checkbox("Mode rapide (plus rapide, moins précis)", value=True)

col1, col2 = st.columns([2,1])

with col1:
    video_file = st.file_uploader("Charger une vidéo", type=["mp4", "avi", "mov", "mkv"])
    user_name = st.text_input("Nom utilisateur", value="Boubacar")
    user_email = st.text_input("Email", value="Boubacar@example.com")
    run_btn = st.button("Lancer l'analyse")

with col2:
    st.subheader("Résultats")
    out_video_placeholder = st.empty()
    counts_placeholder = st.empty()
    progress_bar = st.progress(0)
    progress_text = st.empty()

if run_btn and video_file is not None:
    # Save upload
    os.makedirs("uploads", exist_ok=True)
    src_path = os.path.join("uploads", video_file.name)
    with open(src_path, "wb") as f:
        f.write(video_file.read())

    # Probe video for size to default line
    cap = cv2.VideoCapture(src_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 360
    cap.release()

    def parse_point(s, default):
        try:
            x, y = s.split(',')
            return (int(x.strip()), int(y.strip()))
        except Exception:
            return default

    p1_t = parse_point(p1, (0, height//2))
    p2_t = parse_point(p2, (width, height//2))

    # DB session
    db: Session = next(get_db())

    # Upsert user
    user = db.execute(select(User).where(User.email == user_email)).scalar_one_or_none()
    if user is None:
        user = User(name=user_name, email=user_email, role="user")
        db.add(user)
        db.commit()
        db.refresh(user)

    # Video row
    video = Video(title=video_file.name, path=src_path, fps=None, width=width, height=height)
    db.add(video)
    db.commit()
    db.refresh(video)

    # Run row
    run = Run(user_id=user.id, video_id=video.id, model_name=model_name, conf=conf)
    db.add(run)
    db.commit()
    db.refresh(run)

    # Output paths
    os.makedirs("outputs", exist_ok=True)
    out_path = os.path.join("outputs", os.path.splitext(os.path.basename(src_path))[0] + "_annotated.mp4")

    with st.spinner("Traitement en cours..."):
        # Derive performance params
        if fast_mode:
            vid_stride, max_det, iou, commit_every = 2, 50, 0.5, 30
        else:
            vid_stride, max_det, iou, commit_every = 1, 300, 0.7, 10

        # Progress callback for UI
        def on_progress(done: int, total: int, counts_dict: dict):
            pct = int(min(100, (done / total) * 100)) if total else 0
            progress_bar.progress(pct)
            progress_text.write({"progress": f"{pct}%", "counts": counts_dict})

        out_video, out_csv, counts = process_video(
            source_path=src_path,
            output_path=out_path,
            model_name=model_name,
            conf=conf,
            db=db,
            run_id=run.id,
            line_p1=p1_t,
            line_p2=p2_t,
            vid_stride=vid_stride,
            max_det=max_det,
            iou=iou,
            commit_every=commit_every,
            progress_cb=on_progress,
        )

    # Update run outputs
    run.output_video_path = out_video
    run.output_csv_path = out_csv
    db.commit()

    st.success("Analyse terminée")

    # Show counts
    counts_placeholder.write(counts)

    # Display video (first frame as preview)
    st.video(out_video)

    # Report
    schema_text = (
        "Tables: users(id,name,email,role); videos(id,title,path,fps,width,height,created_at); "
        "runs(id,user_id,video_id,started_at,model_name,conf,tracker,output_video_path,output_csv_path); "
        "detection_events(id,run_id,frame_index,cls_name,track_id,x1,y1,x2,y2); "
        "count_summaries(id,run_id,cls_name,direction,total)."
    )
    report_path = os.path.join("outputs", os.path.splitext(os.path.basename(src_path))[0] + "_rapport.docx")
    generate_report(report_path, counts, schema_text, None, db, run.id)
    st.download_button("Télécharger le rapport", data=open(report_path, 'rb').read(), file_name=os.path.basename(report_path))

