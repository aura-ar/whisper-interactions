import dataclasses
import asyncio
import logging
import os
import time
import torch
import gc
from dataclasses import dataclass
from typing import Optional

import numpy as np
from faster_whisper import WhisperModel
from livekit import rtc
from livekit.agents import APIConnectionError, APIConnectOptions, stt
from livekit.agents.utils import AudioBuffer
import threading

logger = logging.getLogger(__name__)

# This module wraps OpenAI Whisper in a LiveKit-compatible STT component.
# The model is loaded once and reused across sessions to reduce startup overhead
# while still accepting audio buffers for transcription.


@dataclass
class WhisperOptions:
    language: str
    model: str
    device: str
    compute_type: str
    model_cache_directory: Optional[str]

_SHARED_MODEL = None
_MODEL_LOCK = threading.Lock()
_INFERENCE_LOCK = threading.Lock()


class WhisperSTT(stt.STT):
    # A single WhisperModel instance is shared for all STT requests so multiple
    # agents or sessions do not repeatedly load the same large model into memory.
    def __init__(
        self,
        model: str = "small",
        language: str = "en",
        device: str = "cpu",
        compute_type: str = "int8",
        model_cache_directory: Optional[str] = None,
    ):
        # Initialize the LiveKit STT contract and then create or reuse the Whisper
        # model instance according to the configured device and compute settings.
        super().__init__(
            capabilities=stt.STTCapabilities(
                streaming=False,
                interim_results=False,
            )
        )

        self._opts = WhisperOptions(
            language=language,
            model=model,
            device=device,
            compute_type=compute_type,
            model_cache_directory=model_cache_directory,
        )

        self._model = None
        self._initialize_model()

    def _initialize_model(self):
        # This method implements a simple model cache so the expensive Whisper load
        # happens only once across instances of the class.
        global _SHARED_MODEL

        if _SHARED_MODEL is not None:
            self._model = _SHARED_MODEL
            logger.info("Using cached Whisper model.")
            return


        with _MODEL_LOCK:

            if _SHARED_MODEL is not None:
                self._model = _SHARED_MODEL
                logger.info("Using cached Whisper model.")
                return


            logger.info(
                "Loading Whisper model: %s on %s (%s)",
                self._opts.model,
                self._opts.device,
                self._opts.compute_type,
            )


            self._model = WhisperModel(
                model_size_or_path=self._opts.model,
                device=self._opts.device,
                compute_type=self._opts.compute_type,
            )


            _SHARED_MODEL = self._model


            logger.info(
                "Whisper model loaded successfully."
            )
        

    def _sanitize_options(self, language: Optional[str] = None) -> WhisperOptions:
        # Copy the configured model settings so a call-specific language override
        # can be applied without mutating the original instance configuration.
        options = dataclasses.replace(self._opts)
        if language:
            options.language = language
        return options

    async def _recognize_impl(
        self,
        buffer: AudioBuffer,
        *,
        language: Optional[str],
        conn_options: APIConnectOptions,
    ) -> stt.SpeechEvent:
        # Convert the LiveKit audio buffer into WAV bytes, infer the speech text,
        # and return the final transcription object that LiveKit expects.
        try:
            options = self._sanitize_options(language=language)

            logger.info("Received audio buffer. Transcribing...")

            logger.info("Whisper received audio")
            audio_frame = rtc.combine_audio_frames(buffer)
            wav_bytes = audio_frame.to_wav_bytes()

            audio_int16 = np.frombuffer(wav_bytes, dtype=np.int16)
            audio_float32 = audio_int16.astype(np.float32) / 32768.0

            start_time = time.time()

            full_text = await asyncio.to_thread(
                self._transcribe_audio,
                audio_float32,
                options.language,
            )

            elapsed = time.time() - start_time
            logger.info("Whisper STT completed in %.2fs. Text: %s", elapsed, full_text)

            return stt.SpeechEvent(
                type=stt.SpeechEventType.FINAL_TRANSCRIPT,
                alternatives=[
                    stt.SpeechData(
                        text=full_text,
                        language=options.language,
                    )
                ],
            )

        except Exception as e:
            logger.exception("Whisper STT error: %s", e)
            raise APIConnectionError() from e

    def _transcribe_audio(self, audio_float32, language):
        # faster-whisper performs inference while its segment iterator is consumed.
        # Keep both operations off the event loop and serialize access to the shared model.
        with _INFERENCE_LOCK:
            segments, _ = self._model.transcribe(
                audio_float32,
                language=language,
                beam_size=1,
                best_of=1,
                temperature=0.0,
                vad_filter=False,
                condition_on_previous_text=False,
                compression_ratio_threshold=2.4,
                log_prob_threshold=-1.0,
                no_speech_threshold=0.55,
            )
            return " ".join(
                segment.text.strip()
                for segment in segments
                if segment.text.strip()
            ).strip()

    def __del__(self):
        # Best-effort cleanup for memory pressure after a transcription object is
        # destroyed, without preventing the shared global model from staying warm.
        global _SHARED_MODEL

        gc.collect()

        try:
            torch.cuda.empty_cache()
        except:
            pass