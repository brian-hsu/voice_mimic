from __future__ import annotations

import argparse
import json
from pathlib import Path
import wave


def _print_payload(payload: dict[str, object]) -> None:
    print(json.dumps(payload, ensure_ascii=False), flush=True)


def _error_payload(exc: Exception) -> dict[str, object]:
    return {
        "ok": False,
        "error": f"{exc.__class__.__name__}: {exc}",
    }


def _probe_runtime() -> int:
    try:
        try:
            import torch  # noqa: F401
        except Exception:
            device = "cpu"
        else:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        import diffusers as _diffusers  # noqa: F401
        from cosyvoice.cli.cosyvoice import AutoModel as _AutoModel  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        _print_payload(_error_payload(exc))
        return 1

    _print_payload(
        {
            "ok": True,
            "device": device,
        }
    )
    return 0


def _chunk_to_waveform(speech):
    import numpy as np

    if speech is None:
        return np.zeros(0, dtype=np.float32)
    if hasattr(speech, "detach"):
        speech = speech.detach()
    if hasattr(speech, "cpu"):
        speech = speech.cpu()
    if hasattr(speech, "numpy"):
        speech = speech.numpy()
    waveform = np.asarray(speech, dtype=np.float32)
    return waveform.reshape(-1)


def _safe_normalize(waveform):
    import numpy as np

    peak = float(np.max(np.abs(waveform))) if waveform.size else 0.0
    if peak <= 1e-8 or peak <= 0.98:
        return waveform.astype(np.float32, copy=False)
    return (waveform / peak * 0.98).astype(np.float32, copy=False)


def _write_pcm16_wav(output_path: Path, waveform, sample_rate: int) -> None:
    import numpy as np

    pcm16 = np.clip(waveform, -1.0, 1.0)
    pcm16 = (pcm16 * 32767.0).astype(np.int16, copy=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output_path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm16.tobytes())


def _convert(model_dir: Path, source_path: Path, reference_path: Path, output_path: Path) -> int:
    try:
        import numpy as np
        from cosyvoice.cli.cosyvoice import AutoModel

        if not model_dir.exists():
            raise FileNotFoundError(f"找不到 CosyVoice 模型目錄：{model_dir}")

        model = AutoModel(model_dir=str(model_dir))
        chunks: list[np.ndarray] = []
        try:
            iterator = model.inference_vc(
                str(source_path),
                str(reference_path),
                stream=False,
            )
            for chunk in iterator:
                waveform = _chunk_to_waveform(chunk.get("tts_speech"))
                if waveform.size > 0:
                    chunks.append(waveform)
        except TypeError:
            for chunk in model.inference_vc(str(source_path), str(reference_path)):
                waveform = _chunk_to_waveform(chunk.get("tts_speech"))
                if waveform.size > 0:
                    chunks.append(waveform)

        if not chunks:
            raise RuntimeError("CosyVoice VC 未回傳任何音訊片段。")

        output_waveform = np.concatenate(chunks).astype(np.float32, copy=False)
        output_waveform = _safe_normalize(output_waveform)
        sample_rate = int(getattr(model, "sample_rate", 22050))
        _write_pcm16_wav(output_path, output_waveform, sample_rate)
    except Exception as exc:  # noqa: BLE001
        _print_payload(_error_payload(exc))
        return 1

    _print_payload(
        {
            "ok": True,
            "chunk_count": len(chunks),
            "sample_rate": sample_rate,
        }
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="CosyVoice external runtime runner")
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--convert", action="store_true")
    parser.add_argument("--model-dir")
    parser.add_argument("--source")
    parser.add_argument("--reference")
    parser.add_argument("--output")
    args = parser.parse_args()

    if args.probe:
        return _probe_runtime()
    if not args.convert:
        parser.error("請指定 --probe 或 --convert")

    missing_args = [
        name
        for name, value in (
            ("--model-dir", args.model_dir),
            ("--source", args.source),
            ("--reference", args.reference),
            ("--output", args.output),
        )
        if not value
    ]
    if missing_args:
        parser.error(f"缺少必要參數：{', '.join(missing_args)}")

    return _convert(
        model_dir=Path(args.model_dir),
        source_path=Path(args.source),
        reference_path=Path(args.reference),
        output_path=Path(args.output),
    )


if __name__ == "__main__":
    raise SystemExit(main())
