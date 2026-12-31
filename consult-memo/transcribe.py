"""녹음 파일을 한국어 글로 받아쓴다 (faster-whisper, 인터넷에 올리지 않고 PC 안에서만 처리).

사용법:
    py transcribe.py 녹음.m4a
    py transcribe.py 녹음.m4a --model medium     # 노트북에서 너무 느릴 때
    py transcribe.py 녹음.m4a --out 결과.txt

결과는 기본으로 녹음 파일 옆에 같은 이름의 .txt로 저장한다(시간 표시 포함).
그래픽카드(NVIDIA)가 있으면 그걸 쓰고, 없거나 실패하면 CPU로 돌린다.
"""
import argparse
import os
import sys
import time
from pathlib import Path


def fmt(sec: float) -> str:
    m, s = divmod(int(sec), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def add_nvidia_dlls() -> None:
    """pip로 설치한 그래픽카드 파일(nvidia-cublas-cu12, nvidia-cudnn-cu12)을 찾을 수 있게 경로에 넣는다."""
    if os.name != "nt":
        return
    import site

    for base in site.getsitepackages() + [site.getusersitepackages()]:
        for sub in ("cublas", "cudnn"):
            d = Path(base) / "nvidia" / sub / "bin"
            if d.is_dir():
                os.add_dll_directory(str(d))
                os.environ["PATH"] = str(d) + os.pathsep + os.environ.get("PATH", "")


def load_model(name: str, device: str):
    add_nvidia_dlls()
    from faster_whisper import WhisperModel

    if device in ("auto", "cuda"):
        try:
            model = WhisperModel(name, device="cuda", compute_type="float16")
            return model, "그래픽카드"
        except Exception as e:  # 그래픽카드가 없거나 드라이버 문제
            if device == "cuda":
                raise
            print(f"그래픽카드를 쓸 수 없어 CPU로 돌립니다 ({type(e).__name__})", file=sys.stderr)
    return WhisperModel(name, device="cpu", compute_type="int8"), "CPU"


def main() -> int:
    p = argparse.ArgumentParser(description="녹음 파일 한국어 받아쓰기")
    p.add_argument("audio", help="녹음 파일 경로 (m4a, mp3, wav 등)")
    p.add_argument("--model", default="large-v3", help="large-v3(기본, 가장 정확) / medium / small")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--out", help="결과 파일 경로 (기본: 녹음 파일 옆 .txt)")
    a = p.parse_args()

    audio = Path(a.audio)
    if not audio.exists():
        print(f"파일이 없습니다: {audio}", file=sys.stderr)
        return 1
    out = Path(a.out) if a.out else audio.with_suffix(".txt")

    t0 = time.time()

    def run(device: str):
        model, where = load_model(a.model, device)
        print(f"모델 {a.model} ({where}) 준비 완료. 받아쓰는 중...", file=sys.stderr)
        segments, info = model.transcribe(str(audio), language="ko", vad_filter=True)
        lines = []
        for s in segments:  # 실제 계산은 여기서 일어난다(그래픽카드 오류도 여기서 난다)
            line = f"[{fmt(s.start)}] {s.text.strip()}"
            lines.append(line)
            print(line, flush=True)
        return lines, info

    try:
        lines, info = run(a.device)
    except Exception as e:
        if a.device != "auto":
            raise
        # 그래픽카드 모델은 불러와져도 계산 단계에서 cuBLAS·cuDNN 파일이 없어 실패할 수 있다
        print(f"그래픽카드 계산 실패 → CPU로 다시 합니다 ({e})", file=sys.stderr)
        lines, info = run("cpu")

    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        f"\n완료: 녹음 {fmt(info.duration)} → {fmt(time.time() - t0)} 걸림. 저장: {out}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
