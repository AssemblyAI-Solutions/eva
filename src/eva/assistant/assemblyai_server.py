"""AssemblyAI Voice Agent API assistant server.

Bridges audio between a Twilio-framed WebSocket (user simulator) and the
AssemblyAI Voice Agent API at ``wss://agents.assemblyai.com/v1/ws``. Handles
tool calls via the local ToolExecutor and records conversation events in the
audit log.

Modeled on openai_realtime_server.py — same I/O contract, same audio bridge,
different upstream event names. AssemblyAI's tool-call protocol differs from
OpenAI's: tool results must be sent AFTER the corresponding ``reply.done``,
not immediately on ``tool.call``.
"""

import asyncio
import base64
import json
import os
import time
from dataclasses import dataclass, field
from typing import Any

import uvicorn
import websockets
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from eva.assistant.audio_bridge import (
    FrameworkLogWriter,
    MetricsLogWriter,
    create_twilio_media_message,
    mulaw_8k_to_pcm16_24k,
    parse_twilio_media_message,
    pcm16_24k_to_mulaw_8k,
    sync_buffer_to_position,
)
from eva.assistant.base_server import INITIAL_MESSAGE, AbstractAssistantServer
from eva.models.config import SpeechToSpeechConfig
from eva.utils.logging import get_logger
from eva.utils.prompt_manager import PromptManager

logger = get_logger(__name__)

ASSEMBLYAI_SAMPLE_RATE = 24000
ASSEMBLYAI_WS_URL = "wss://agents.assemblyai.com/v1/ws"

MULAW_CHUNK_SIZE = 160  # 20 ms at 8 kHz
MULAW_CHUNK_DURATION_S = 0.02


def _wall_ms() -> str:
    return str(int(round(time.time() * 1000)))


@dataclass
class _UserTurnRecord:
    speech_started_wall_ms: str = ""
    speech_stopped_wall_ms: str = ""
    transcript: str = ""
    flushed: bool = False


@dataclass
class _AssistantResponseState:
    first_audio_wall_ms: str | None = None
    responding: bool = False
    transcript_text: str = ""
    interrupted: bool = False


@dataclass
class _PendingToolResult:
    call_id: str
    result: Any


class AssemblyAIAssistantServer(AbstractAssistantServer):
    """Assistant server backed by AssemblyAI's Voice Agent API."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

        self._audio_sample_rate = ASSEMBLYAI_SAMPLE_RATE

        prompt_manager = PromptManager()
        self._system_prompt: str = prompt_manager.get_prompt(
            "realtime_agent.system_prompt",
            agent_personality=self.agent.description,
            agent_instructions=self.agent.instructions,
            datetime=self.current_date_time,
        )

        self._tools: list[dict] = self._build_aai_tools()

        self._user_turn: _UserTurnRecord | None = None
        self._assistant_state = _AssistantResponseState()
        self._stream_sid: str = ""

        self._user_speaking: bool = False
        self._bot_speaking: bool = False
        self._session_ready = asyncio.Event()

        # Pending tool results — accumulated on tool.call, flushed on reply.done
        self._pending_tool_results: list[_PendingToolResult] = []

        # User speech start timestamp from audio_interface (source of truth)
        self._audio_interface_speech_start_ts: str | None = None

        if not isinstance(self.pipeline_config, SpeechToSpeechConfig):
            logger.error("Pipeline config is not SpeechToSpeechConfig")
            return

        s2s = self.pipeline_config.s2s_params
        self._api_key: str | None = s2s.get("api_key") or os.environ.get("ASSEMBLYAI_API_KEY")
        self._voice: str = s2s.get("voice", "ivy")
        # `model` is required by RunConfig validation; use it as a label in metrics
        self._model: str = s2s.get("model", "voice-agent")

    # ── Lifecycle ─────────────────────────────────────────────────────

    async def start(self) -> None:
        if self._running:
            logger.warning("Server already running")
            return

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._fw_log = FrameworkLogWriter(self.output_dir)
        self._metrics_log = MetricsLogWriter(self.output_dir)

        self._app = FastAPI()

        @self._app.websocket("/ws")
        async def websocket_endpoint(websocket: WebSocket):
            await websocket.accept()
            await self._handle_session(websocket)

        @self._app.websocket("/")
        async def websocket_root(websocket: WebSocket):
            await websocket.accept()
            await self._handle_session(websocket)

        config = uvicorn.Config(
            self._app,
            host="0.0.0.0",
            port=self.port,
            log_level="warning",
            lifespan="off",
        )
        self._server = uvicorn.Server(config)
        self._running = True
        self._server_task = asyncio.create_task(self._server.serve())

        while not self._server.started:
            await asyncio.sleep(0.01)

        logger.info(f"AssemblyAI Voice Agent server started on ws://localhost:{self.port}")

    async def _shutdown(self) -> None:
        if not self._running:
            return
        self._running = False

        if self._server:
            self._server.should_exit = True
            if self._server_task:
                try:
                    await asyncio.wait_for(self._server_task, timeout=5.0)
                except TimeoutError:
                    self._server_task.cancel()
                    try:
                        await self._server_task
                    except asyncio.CancelledError:
                        pass
                except (asyncio.CancelledError, KeyboardInterrupt):
                    pass
            self._server = None
            self._server_task = None

        logger.info(f"AssemblyAI server stopped on port {self.port}")

    # ── Per-session handler ──────────────────────────────────────────

    async def _handle_session(self, websocket: WebSocket) -> None:
        if not self._api_key:
            raise ValueError("API key required for AssemblyAI (set ASSEMBLYAI_API_KEY)")

        logger.info("Client connected to AssemblyAI server")

        # Reset per-session state
        self._user_turn = None
        self._assistant_state = _AssistantResponseState()
        self._stream_sid = self.conversation_id
        self._user_speaking = False
        self._bot_speaking = False
        self._session_ready.clear()
        self._pending_tool_results = []

        headers = {"Authorization": f"Bearer {self._api_key}"}

        try:
            logger.info("Connecting to AssemblyAI Voice Agent API")
            async with websockets.connect(
                ASSEMBLYAI_WS_URL,
                additional_headers=headers,
                max_size=None,
            ) as aai_ws:
                session_msg = {
                    "type": "session.update",
                    "session": {
                        "system_prompt": self._system_prompt,
                        "greeting": INITIAL_MESSAGE,
                        "input": {"format": {"encoding": "audio/pcm"}},
                        "output": {
                            "voice": self._voice,
                            "format": {"encoding": "audio/pcm"},
                        },
                        "tools": self._tools,
                    },
                }
                await aai_ws.send(json.dumps(session_msg))

                audio_output_queue: asyncio.Queue[bytes] = asyncio.Queue()
                forward_task = asyncio.create_task(self._forward_user_audio(websocket, aai_ws))
                receive_task = asyncio.create_task(self._process_aai_events(aai_ws, audio_output_queue))
                pacer_task = asyncio.create_task(self._pace_audio_output(websocket, audio_output_queue))

                done, pending = await asyncio.wait(
                    [forward_task, receive_task, pacer_task],
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for task in pending:
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
                for task in done:
                    if task.exception():
                        logger.error(f"Session task failed: {task.exception()}")

        except Exception as e:
            logger.error(f"AssemblyAI session error: {e}", exc_info=True)
        finally:
            logger.info("Client disconnected from AssemblyAI server")

    # ── Audio output pacer (AssemblyAI -> Twilio WS at real-time rate) ─

    async def _pace_audio_output(self, websocket: WebSocket, audio_output_queue: asyncio.Queue[bytes]) -> None:
        next_send_time = time.monotonic()
        try:
            while True:
                try:
                    chunk = await asyncio.wait_for(audio_output_queue.get(), timeout=1.0)
                except TimeoutError:
                    continue

                twilio_msg = create_twilio_media_message(self._stream_sid, chunk)
                try:
                    await websocket.send_text(twilio_msg)
                except Exception as e:
                    logger.error(f"Error sending audio to Twilio WS: {e}")
                    return

                now = time.monotonic()
                if next_send_time <= now:
                    next_send_time = now
                next_send_time += MULAW_CHUNK_DURATION_S
                sleep_duration = next_send_time - time.monotonic()
                if sleep_duration > 0:
                    await asyncio.sleep(sleep_duration)
        except asyncio.CancelledError:
            pass

    # ── User audio forwarding (Twilio WS -> AssemblyAI) ───────────────

    async def _forward_user_audio(self, websocket: WebSocket, aai_ws: Any) -> None:
        try:
            # Wait for session.ready before sending audio
            await self._session_ready.wait()

            while True:
                raw = await websocket.receive_text()
                data = json.loads(raw)
                event_type = data.get("event")

                if event_type == "start":
                    self._stream_sid = data.get("start", {}).get("streamSid", self.conversation_id)
                    logger.debug(f"Twilio stream started: streamSid={self._stream_sid}")
                    continue

                if event_type == "stop":
                    logger.debug("Twilio stream stopped")
                    break

                if event_type == "user_speech_start":
                    self._audio_interface_speech_start_ts = data.get("timestamp_ms")
                    continue

                if event_type != "media":
                    continue

                mulaw_bytes = parse_twilio_media_message(raw)
                if mulaw_bytes is None:
                    continue

                pcm16_24k = mulaw_8k_to_pcm16_24k(mulaw_bytes)

                if not self._bot_speaking:
                    sync_buffer_to_position(self.assistant_audio_buffer, len(self.user_audio_buffer))
                self.user_audio_buffer.extend(pcm16_24k)

                audio_b64 = base64.b64encode(pcm16_24k).decode("ascii")
                await aai_ws.send(json.dumps({"type": "input.audio", "audio": audio_b64}))

        except WebSocketDisconnect:
            logger.debug("Twilio WebSocket disconnected")
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error(f"Error forwarding user audio: {e}", exc_info=True)

    # ── AssemblyAI event processing ──────────────────────────────────

    async def _process_aai_events(self, aai_ws: Any, audio_output_queue: asyncio.Queue[bytes]) -> None:
        try:
            async for raw in aai_ws:
                try:
                    evt = json.loads(raw)
                except json.JSONDecodeError:
                    logger.warning(f"Non-JSON AAI message: {raw[:120]}")
                    continue

                try:
                    await self._handle_aai_event(evt, aai_ws, audio_output_queue)
                except Exception as e:
                    logger.error(f"Error handling AAI event {evt.get('type', '?')}: {e}", exc_info=True)
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error(f"Error in AAI event loop: {e}", exc_info=True)

    async def _handle_aai_event(
        self, evt: dict, aai_ws: Any, audio_output_queue: asyncio.Queue[bytes]
    ) -> None:
        t = evt.get("type", "")

        match t:
            case "session.ready":
                session_id = evt.get("session_id", "")
                logger.info(f"AssemblyAI session ready: session_id={session_id}")
                self._session_ready.set()

            case "session.updated":
                logger.debug("AssemblyAI session updated")

            case "input.speech.started":
                await self._on_speech_started()

            case "input.speech.stopped":
                await self._on_speech_stopped()

            case "transcript.user":
                await self._on_user_transcript(evt)

            case "transcript.user.delta":
                pass  # partial — ignore

            case "reply.started":
                await self._on_reply_started()

            case "reply.audio":
                await self._on_reply_audio(evt, audio_output_queue)

            case "transcript.agent":
                # Final agent transcript for this reply (includes interrupted flag)
                text = (evt.get("text", "") or "").strip()
                if text:
                    self._assistant_state.transcript_text = text
                if evt.get("interrupted"):
                    self._assistant_state.interrupted = True

            case "tool.call":
                await self._on_tool_call(evt)

            case "reply.done":
                await self._on_reply_done(evt, aai_ws)

            case "session.error":
                logger.error(f"AssemblyAI session.error: code={evt.get('code')} msg={evt.get('message')}")

            case _:
                logger.debug(f"Unhandled AAI event: {t}")

    # ── Event handlers ────────────────────────────────────────────────

    async def _on_speech_started(self) -> None:
        self._user_speaking = True
        wall = _wall_ms()

        # If assistant was responding, flush interrupted partial (defensive — usually transcript.agent w/ interrupted=true arrives instead)
        if self._assistant_state.responding and self._assistant_state.transcript_text:
            partial = self._assistant_state.transcript_text + " [interrupted]"
            self.audit_log.append_assistant_output(
                partial,
                timestamp_ms=self._assistant_state.first_audio_wall_ms,
            )
            if self._fw_log:
                self._fw_log.s2s_transcript(partial)
                self._fw_log.turn_end(was_interrupted=True)
            self._assistant_state = _AssistantResponseState()

        if not self._user_turn or self._user_turn.flushed:
            start_ts = self._audio_interface_speech_start_ts or wall
            self._user_turn = _UserTurnRecord(speech_started_wall_ms=start_ts)
            if self._fw_log:
                self._fw_log.turn_start(timestamp_ms=int(start_ts))
            self._audio_interface_speech_start_ts = None

    async def _on_speech_stopped(self) -> None:
        self._user_speaking = False
        wall = _wall_ms()
        if self._user_turn:
            self._user_turn.speech_stopped_wall_ms = wall
        else:
            self._user_turn = _UserTurnRecord(speech_stopped_wall_ms=wall)

    async def _on_user_transcript(self, evt: dict) -> None:
        transcript = (evt.get("text", "") or "").strip()
        if not transcript:
            return

        timestamp_ms = None
        if self._user_turn:
            timestamp_ms = self._user_turn.speech_started_wall_ms or None
            self._user_turn.transcript = transcript
            self._user_turn.flushed = True

        self.audit_log.append_user_input(transcript, timestamp_ms=timestamp_ms)
        logger.debug(f"User transcript: {transcript[:80]}")

    async def _on_reply_started(self) -> None:
        # Reset per-reply state; assistant_state may already have been initialized by first reply.audio
        if not self._assistant_state.responding:
            self._assistant_state.responding = True

    async def _on_reply_audio(self, evt: dict, audio_output_queue: asyncio.Queue[bytes]) -> None:
        b64 = evt.get("data", "") or ""
        if not b64:
            return

        pcm16_bytes = base64.b64decode(b64)

        if self._assistant_state.first_audio_wall_ms is None:
            self._assistant_state.first_audio_wall_ms = _wall_ms()
            self._assistant_state.responding = True
            self._bot_speaking = True

            if self._user_turn and self._user_turn.speech_stopped_wall_ms and self._metrics_log:
                latency_ms = int(self._assistant_state.first_audio_wall_ms) - int(
                    self._user_turn.speech_stopped_wall_ms
                )
                if 0 < latency_ms < 30_000:
                    self._metrics_log.write_latency("model_response", latency_ms / 1000, self._model)

        if not self._user_speaking:
            sync_buffer_to_position(self.user_audio_buffer, len(self.assistant_audio_buffer))
        self.assistant_audio_buffer.extend(pcm16_bytes)

        try:
            mulaw_bytes = pcm16_24k_to_mulaw_8k(pcm16_bytes)
            offset = 0
            while offset < len(mulaw_bytes):
                chunk = mulaw_bytes[offset : offset + MULAW_CHUNK_SIZE]
                offset += MULAW_CHUNK_SIZE
                await audio_output_queue.put(chunk)
        except Exception as e:
            logger.error(f"Error converting audio for output queue: {e}")

    async def _on_tool_call(self, evt: dict) -> None:
        """Execute the tool immediately; defer sending tool.result until reply.done."""
        call_id = evt.get("call_id", "")
        name = evt.get("name", "")
        args = evt.get("arguments", {}) or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {}

        logger.info(f"Tool call: {name}({json.dumps(args)})")

        result = await self.execute_tool(name, args)

        if self._fw_log:
            self._fw_log.write(
                "tool_call",
                {
                    "frame": "tool_call",
                    "tool_name": name,
                    "arguments": args,
                    "result": result,
                },
            )

        self._pending_tool_results.append(_PendingToolResult(call_id=call_id, result=result))

    async def _on_reply_done(self, evt: dict, aai_ws: Any) -> None:
        status = evt.get("status", "")
        interrupted = status == "interrupted" or self._assistant_state.interrupted

        # Send / discard pending tool results based on whether we were interrupted
        if self._pending_tool_results:
            if interrupted:
                logger.debug(f"Discarding {len(self._pending_tool_results)} pending tool results (interrupted)")
            else:
                for pending in self._pending_tool_results:
                    payload = {
                        "type": "tool.result",
                        "call_id": pending.call_id,
                        "result": json.dumps(pending.result) if not isinstance(pending.result, str) else pending.result,
                    }
                    await aai_ws.send(json.dumps(payload))
            self._pending_tool_results.clear()

        # Log the assistant's spoken response (if any)
        content = self._assistant_state.transcript_text.strip()
        audio_was_streamed = self._assistant_state.first_audio_wall_ms is not None

        if content:
            display = content + (" [interrupted]" if interrupted else "")
            timestamp = self._assistant_state.first_audio_wall_ms or _wall_ms()
            self.audit_log.append_assistant_output(display, timestamp_ms=timestamp)
            if self._fw_log:
                self._fw_log.llm_response(display)
                self._fw_log.turn_end(was_interrupted=interrupted)
        elif audio_was_streamed:
            logger.debug("reply.done: audio streamed but no transcript — skipping text entry")

        if audio_was_streamed:
            self._bot_speaking = False
        self._assistant_state = _AssistantResponseState()

    # ── Tool conversion ───────────────────────────────────────────────

    def _build_aai_tools(self) -> list[dict]:
        """Convert agent tools to AssemblyAI session.tools format.

        AssemblyAI uses a flat format: {type, name, description, parameters}.
        """
        tools: list[dict] = []
        if not self.agent.tools:
            return tools

        for tool in self.agent.tools:
            tools.append(
                {
                    "type": "function",
                    "name": tool.function_name,
                    "description": f"{tool.name}: {tool.description}",
                    "parameters": {
                        "type": "object",
                        "properties": tool.get_parameter_properties(),
                        "required": tool.get_required_param_names(),
                    },
                }
            )
        return tools
