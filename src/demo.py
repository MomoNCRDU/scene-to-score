import argparse
from pathlib import Path

from . import ROOT, DATA, MUSIC, CATALOG, SCENE_MODEL, EMOTIONS
from .inference import MusicLibrary, ScenePredictor, recommend, mux


def build_app(run=MUSIC, catalog=CATALOG, scene_model=SCENE_MODEL, allow_smoke=False):
    import gradio as gr

    music = MusicLibrary(run, catalog, allow_smoke)
    scene = ScenePredictor(scene_model)

    def analyze(video, strategy):
        if not video:
            raise gr.Error("Upload a video first.")
        try:
            probs, seconds, fallback = scene.predict_video(video)
            va, tracks = recommend(music.frame, probs, strategy)
            emotions = {
                EMOTIONS[i]: round(float(probs[i]), 4)
                for i in probs.argsort()[-6:][::-1]
            }
            columns = [
                "rank",
                "song_id",
                "dataset",
                "pred_genre",
                "pred_valence",
                "pred_arousal",
                "distance",
            ]
            table = (
                tracks[columns]
                .round({"pred_valence": 2, "pred_arousal": 2, "distance": 4})
                .values.tolist()
            )
            choices = [
                (f"{r.rank}. {r.song_id} · {r.pred_genre}", r.song_id)
                for r in tracks.itertuples()
            ]
            msg = f"Scene: V={va[0]:.2f}, A={va[1]:.2f}" + (
                " · Sampled frames" if fallback else ""
            )
            state = dict(video=video, duration=seconds, ids=tracks.song_id.tolist())
            return (
                emotions,
                table,
                gr.update(choices=choices, value=choices[0][1]),
                state,
                msg,
            )
        except Exception as exc:
            raise gr.Error(f"Analysis failed: {exc}") from exc

    def preview(track):
        return music.track(track) if track else None

    def generate(video, track, state):
        if (
            not state
            or video != state.get("video")
            or track not in state.get("ids", [])
        ):
            raise gr.Error("Analyze the video and select a recommended track.")
        try:
            return mux(video, music.track(track), state["duration"])
        except Exception as exc:
            raise gr.Error(str(exc)) from exc

    def add(audio):
        try:
            return music.add(audio)
        except Exception as exc:
            raise gr.Error(str(exc)) from exc

    with gr.Blocks(title="Scene2Score") as app:
        gr.Markdown("# Scene2Score\nUpload a video and find a soundtrack (up to 120s).")
        counts = music.frame.dataset.value_counts()
        gr.Markdown(
            f"**Library:** DEAM ({counts.get('deam', 0):,} soundtracks) and FMA ({counts.get('fma', 0):,} soundtracks)"
        )
        if allow_smoke:
            gr.Markdown("**Test model only.**")
        session = gr.State({})
        with gr.Row():
            with gr.Column():
                video = gr.Video(label="Input Video", sources=["upload"], format="mp4")
                strategy = gr.Radio(
                    ["Match", "Contrast"], value="Match", label="Strategy"
                )
                analyze_btn = gr.Button("Analyze", variant="primary")
                msg = gr.Markdown()
                emotions = gr.JSON(label="Top Emotions")
            with gr.Column():
                table = gr.Dataframe(
                    headers=[
                        "Rank",
                        "Track ID",
                        "Source",
                        "Predicted Genre",
                        "Valence",
                        "Arousal",
                        "Distance",
                    ],
                    datatype=[
                        "number",
                        "str",
                        "str",
                        "str",
                        "number",
                        "number",
                        "number",
                    ],
                    interactive=False,
                    label="Top 5 Recommendations",
                )
                song = gr.Dropdown(label="Select Track", choices=[])
                audio = gr.Audio(label="Preview", interactive=False)
                generate_btn = gr.Button("Generate Video")
                result = gr.Video(label="Output Video", interactive=False)
        with gr.Accordion("Add Music", open=False):
            upload = gr.Audio(label="Upload Audio", sources=["upload"], type="filepath")
            add_btn = gr.Button("Add to Library")
            status = gr.Markdown()
        analyze_btn.click(
            analyze, [video, strategy], [emotions, table, song, session, msg]
        )
        song.change(preview, song, audio)
        generate_btn.click(generate, [video, song, session], result)
        add_btn.click(add, upload, status)
    return app.queue(default_concurrency_limit=1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=MUSIC)
    p.add_argument("--catalog", type=Path, default=CATALOG)
    p.add_argument("--scene-model", type=Path, default=SCENE_MODEL)
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--allow-smoke-model", action="store_true")
    p.add_argument("--check-catalog", action="store_true")
    args = p.parse_args()
    if args.check_catalog:
        library = MusicLibrary(args.model, args.catalog, args.allow_smoke_model)
        print(
            library.frame.dataset.value_counts().to_string(),
            f"\nTotal: {len(library.frame):,}",
        )
        return
    paths = [
        DATA / "music",
        DATA / "fma_medium",
        DATA / "music_extra",
        ROOT / "examples" / "outputs",
    ]
    for path in paths[2:]:
        path.mkdir(parents=True, exist_ok=True)
    build_app(
        args.model, args.catalog, args.scene_model, args.allow_smoke_model
    ).launch(
        server_name="127.0.0.1",
        server_port=args.port,
        share=False,
        footer_links=[],
        allowed_paths=[str(p) for p in paths],
    )


if __name__ == "__main__":
    main()
