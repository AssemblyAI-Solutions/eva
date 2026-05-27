"""Forensic latency tracer.

Writes one JSONL line per interesting pipeline frame to ``<output_dir>/trace.jsonl``.
Each entry includes:
- ts_ms: epoch-ms wall clock
- t_rel_ms: ms since first frame logged (handy for diffs)
- direction: "DOWN" (toward output) or "UP" (toward input)
- src: source FrameProcessor class name
- dst: destination FrameProcessor class name
- kind: short frame-type label
- detail: small frame-specific payload (text snippet, audio bytes, etc.)

Designed for forensic latency analysis — diff `trace.jsonl` between an AAI run and
a Deepgram run on the same scenario to attribute per-stage milliseconds.
"""

import json
import time
from pathlib import Path

from pipecat.frames.frames import (
    AudioRawFrame,
    BotSpeakingFrame,
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMRunFrame,
    LLMTextFrame,
    OutputAudioRawFrame,
    StartFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed

from eva.utils.logging import get_logger

logger = get_logger(__name__)


# Map frame class -> short label. None means "skip" (don't log).
# Audio raw frames are logged sparsely (every N) to avoid log explosion.
_FRAME_LABELS = {
    StartFrame: "start",
    UserStartedSpeakingFrame: "USER_started",
    UserStoppedSpeakingFrame: "USER_stopped",
    VADUserStartedSpeakingFrame: "VAD_user_started",
    VADUserStoppedSpeakingFrame: "VAD_user_stopped",
    InterimTranscriptionFrame: "STT_interim",
    TranscriptionFrame: "STT_final",
    LLMRunFrame: "LLM_run",
    LLMFullResponseStartFrame: "LLM_response_start",
    LLMTextFrame: "LLM_text",
    LLMFullResponseEndFrame: "LLM_response_end",
    TTSStartedFrame: "TTS_started",
    TTSStoppedFrame: "TTS_stopped",
    TTSSpeakFrame: "TTS_speak_request",
    BotStartedSpeakingFrame: "BOT_started",
    BotStoppedSpeakingFrame: "BOT_stopped",
    BotSpeakingFrame: "BOT_speaking",
}


class TraceObserver(BaseObserver):
    """Writes high-precision timestamps for each interesting frame to a JSONL file."""

    def __init__(self, output_path: str | Path):
        super().__init__()
        self._path = Path(output_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self._path, "w", buffering=1)
        self._t0_ms: int | None = None
        # Throttle audio-frame logs: only log first audio frame per stream + every Nth thereafter
        self._audio_in_count = 0
        self._audio_out_count = 0
        self._tts_audio_count = 0
        self._llm_text_count = 0
        # Log first chunk + every 50th audio frame; first 5 LLM text frames + every 10th
        self._audio_log_interval = 50
        self._llm_text_log_interval = 10
        self._llm_text_log_first_n = 5
        logger.info(f"TraceObserver writing to {output_path}")

    def _write(self, entry: dict) -> None:
        try:
            self._fh.write(json.dumps(entry) + "\n")
        except Exception as e:
            logger.warning(f"TraceObserver write failed: {e}")

    async def on_push_frame(self, data: FramePushed) -> None:
        frame = data.frame
        # Some frame types we want to log only occasionally to control volume
        cls = type(frame)

        # Throttled audio-frame logging
        if isinstance(frame, InputAudioRawFrame):
            self._audio_in_count += 1
            if self._audio_in_count == 1 or self._audio_in_count % self._audio_log_interval == 0:
                self._log_event(frame, data, "AUDIO_in", detail={"n": self._audio_in_count, "bytes": len(frame.audio)})
            return
        if isinstance(frame, OutputAudioRawFrame) and not isinstance(frame, TTSAudioRawFrame):
            self._audio_out_count += 1
            if self._audio_out_count == 1 or self._audio_out_count % self._audio_log_interval == 0:
                self._log_event(frame, data, "AUDIO_out", detail={"n": self._audio_out_count, "bytes": len(frame.audio)})
            return
        if isinstance(frame, TTSAudioRawFrame):
            self._tts_audio_count += 1
            if self._tts_audio_count == 1 or self._tts_audio_count % self._audio_log_interval == 0:
                self._log_event(frame, data, "TTS_audio", detail={"n": self._tts_audio_count, "bytes": len(frame.audio)})
            return
        if isinstance(frame, AudioRawFrame):
            # other audio raw frames — skip
            return

        # Throttled LLM token logging
        if isinstance(frame, LLMTextFrame):
            self._llm_text_count += 1
            if self._llm_text_count <= self._llm_text_log_first_n or self._llm_text_count % self._llm_text_log_interval == 0:
                self._log_event(frame, data, "LLM_text", detail={"n": self._llm_text_count, "txt": (frame.text or "")[:60]})
            return

        # Look up label
        label = _FRAME_LABELS.get(cls)
        if label is None:
            return

        detail = {}
        if isinstance(frame, (InterimTranscriptionFrame, TranscriptionFrame)):
            detail["text"] = (frame.text or "")[:120]
        elif isinstance(frame, TTSSpeakFrame):
            detail["text"] = (frame.text or "")[:120]

        self._log_event(frame, data, label, detail=detail)

    def _log_event(self, frame, data: FramePushed, kind: str, detail: dict | None = None):
        ts_ms = int(round(time.time() * 1000))
        if self._t0_ms is None:
            self._t0_ms = ts_ms
        t_rel = ts_ms - self._t0_ms
        try:
            src = type(data.source).__name__
        except Exception:
            src = "?"
        try:
            dst = type(data.destination).__name__ if data.destination else None
        except Exception:
            dst = "?"
        entry = {
            "ts_ms": ts_ms,
            "t_rel_ms": t_rel,
            "direction": getattr(data, "direction", None).name if getattr(data, "direction", None) else None,
            "src": src,
            "dst": dst,
            "kind": kind,
        }
        if detail:
            entry["detail"] = detail
        self._write(entry)

    def close(self) -> None:
        try:
            self._fh.flush()
            self._fh.close()
        except Exception:
            pass

    def __del__(self):
        self.close()
