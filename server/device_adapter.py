import asyncio
import json
import logging
import os
import struct
import sys
from datetime import datetime
from typing import Optional

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from config import DEVICE_ADAPTER_PORT as LISTEN_PORT, SERVER_HOST, SERVER_PORT

logger = logging.getLogger(__name__)

LISTEN_HOST = SERVER_HOST
_MAX_PAYLOAD_BYTES = 1_048_576
_READ_TIMEOUT_SECONDS = 30.0
_MAX_CONNECTIONS = 64

# maps vendor-specific field names to our standard schema
VENDOR_KEY_MAP = {
    "vendor_bpm":      "heart_rate",
    "vendor_oxygen":   "spo2",
    "vendor_movement": "activity",
    "alt_temp":        "body_temp",
    "bed_sys":         "systolic_bp",
    "bed_dia":         "diastolic_bp",
}


def translate_payload(raw_payload) -> list:
    if isinstance(raw_payload, dict):
        raw_payload = [raw_payload]
    if not isinstance(raw_payload, list):
        raise ValueError("Device payload must be a JSON object or list of objects")

    standardized = []
    for reading in raw_payload:
        if not isinstance(reading, dict):
            continue
        clean = {VENDOR_KEY_MAP.get(k, k): v for k, v in reading.items()}
        if "patient_id" not in clean or "timestamp" not in clean:
            logger.warning("Adapter dropped reading missing patient_id/timestamp: %s", list(clean.keys()))
            continue
        standardized.append(clean)
    return standardized


_server_writer: Optional[asyncio.StreamWriter] = None
_server_lock: Optional[asyncio.Lock] = None
_conn_sem: Optional[asyncio.Semaphore] = None


def _get_lock() -> asyncio.Lock:
    global _server_lock
    if _server_lock is None:
        _server_lock = asyncio.Lock()
    return _server_lock


def _get_conn_sem() -> asyncio.Semaphore:
    global _conn_sem
    if _conn_sem is None:
        _conn_sem = asyncio.Semaphore(_MAX_CONNECTIONS)
    return _conn_sem


async def _get_server_connection() -> asyncio.StreamWriter:
    global _server_writer
    if _server_writer is not None and not _server_writer.is_closing():
        return _server_writer
    _, writer = await asyncio.open_connection(SERVER_HOST, SERVER_PORT)
    _server_writer = writer
    logger.info("Adapter connected to AI Server at %s:%s", SERVER_HOST, SERVER_PORT)
    return _server_writer


async def _close_server_connection():
    global _server_writer
    if _server_writer is not None:
        try:
            _server_writer.close()
            await _server_writer.wait_closed()
        except Exception:
            pass
        _server_writer = None


async def forward_to_server(clean_batch: list):
    payload = {"sim_date": datetime.now().strftime("%Y-%m-%d"), "readings": clean_batch}
    data = json.dumps(payload).encode("utf-8")
    frame = struct.pack(">I", len(data)) + data

    async with _get_lock():
        for attempt in range(2):
            try:
                writer = await _get_server_connection()
                writer.write(frame)
                await writer.drain()
                return
            except (ConnectionRefusedError, ConnectionResetError, BrokenPipeError, OSError) as exc:
                logger.warning("Adapter forward attempt %d failed: %s", attempt + 1, exc)
                await _close_server_connection()
                if attempt == 0:
                    continue
                logger.warning("Adapter could not reach AI Server on port %s.", SERVER_PORT)


async def _read_bounded(reader: asyncio.StreamReader) -> bytes:
    chunks = []
    total = 0
    while True:
        chunk = await asyncio.wait_for(reader.read(65536), timeout=_READ_TIMEOUT_SECONDS)
        if not chunk:
            break
        total += len(chunk)
        if total > _MAX_PAYLOAD_BYTES:
            raise ValueError(f"Payload exceeds {_MAX_PAYLOAD_BYTES} bytes")
        chunks.append(chunk)
    return b"".join(chunks)


async def handle_device_connection(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
    addr = writer.get_extra_info("peername")
    async with _get_conn_sem():
        logger.info("Device connected: %s", addr)
        try:
            raw = await _read_bounded(reader)
            if raw:
                clean_batch = translate_payload(json.loads(raw.decode("utf-8")))
                if clean_batch:
                    await forward_to_server(clean_batch)
        except (UnicodeDecodeError, json.JSONDecodeError):
            logger.error("Adapter received malformed JSON from %s.", addr)
        except asyncio.TimeoutError:
            logger.warning("Device %s timed out after %.0fs.", addr, _READ_TIMEOUT_SECONDS)
        except (asyncio.IncompleteReadError, ConnectionResetError):
            pass
        except Exception as exc:
            logger.error("Adapter error handling device %s: %s", addr, exc)
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass
            logger.info("Device disconnected: %s", addr)


async def start_adapter():
    server = await asyncio.start_server(handle_device_connection, LISTEN_HOST, LISTEN_PORT)
    addr = server.sockets[0].getsockname()
    logger.info("Device Adapter online on %s:%s -> AI Server port %s", addr[0], addr[1], SERVER_PORT)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(name)s: %(message)s")
    try:
        asyncio.run(start_adapter())
    except KeyboardInterrupt:
        logger.info("Device Adapter shutting down.")
