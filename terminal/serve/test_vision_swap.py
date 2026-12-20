"""serve/test_vision_swap.py - the picture-encoder GPU swap (the buun --mmproj-gpu-swap port) over the engine's
DRAFT FREE / DRAFT LOAD lines, and the Service orchestration that borrows the drafter's VRAM for the image reader
(mock engine + mock reader: no GPU, no pack).

    python -m unittest serve.test_vision_swap -v
"""
from __future__ import annotations

import queue
import sys
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.server import EngineDied, Service, StrataEngine  # noqa: E402


class FakeProc:
    """Stands in for the engine process: answers DRAFT FREE / DRAFT LOAD like `strata --serve` does."""

    def __init__(self, engine):
        self.engine = engine
        self.stdin = self
        self.sent: list[str] = []
        self.killed = False

    def write(self, s):
        self.sent.append(s)
        cmd = s.strip()
        script = self.engine.script
        if script is not None:                      # a scripted answer: lines (float = delay), None = the process ends
            def play():
                for line in script:
                    if self.killed:
                        return
                    if isinstance(line, float):
                        time.sleep(line)
                    else:
                        self.engine.lines.put(line)
            threading.Thread(target=play, daemon=True).start()
            return
        if cmd == "DRAFT FREE":
            if self.engine.fail_free:
                self.engine.lines.put("ERR DRAFT: this engine shape does not swap\n")
            else:
                self.engine.lines.put(f"DRAFT freed_mib={self.engine.freed_mib} kind={self.engine.kind}\n")
        elif cmd == "DRAFT LOAD":
            if self.engine.fail_load:
                self.engine.lines.put("ERR DRAFT: the drafter did not fit\n")
            else:
                self.engine.lines.put(f"DRAFT loaded=1 kind={self.engine.kind} ms=850\n")
        elif cmd == "DIE":
            self.engine.lines.put(None)
        elif cmd.startswith("VRAM"):
            self.engine.lines.put("VRAM reserve_mib=2048 expert_slots=100 expert_cache_mib=200 vram_free_mib=2048\n")

    def flush(self):
        pass

    def poll(self):
        return -9 if self.killed else None

    def kill(self):
        self.killed = True

    def wait(self, timeout=None):
        return -9


class FakeEngine(StrataEngine):
    def __init__(self, *, draft_swap="1", kind="mtp", freed_mib=912):
        super().__init__("strata", ["--max-context", "65536"], lazy=True)
        self.max_context = 65536
        self.unloaded, self.ended = False, False
        self.lines = queue.Queue()
        self.proc = FakeProc(self)
        self.script = None
        self.fail_free = False
        self.fail_load = False
        self.kind = kind
        self.freed_mib = freed_mib
        self.info = {"draft_swap": draft_swap, "vram_elastic": "0"}

    def alive(self):
        return self.proc is not None and self.proc.poll() is None


class FakeVision:
    """The gpu_swap reader: lazy, GPU, with a CPU fallback.  Records what the Service asked of it."""

    def __init__(self, *, gpu_swap=True, cpu_fallback=True):
        self.gpu_swap = gpu_swap
        self.elastic = True
        self.cpu_only = False
        self.elastic_mib = 2048
        self.swap_need_mib = 1536
        self.elastic_idle_s = 120
        self.on_cpu = False
        self.dir = Path("/tmp")
        self._alive = False
        self._cpu_fallback = cpu_fallback
        self.calls: list[str] = []

    def alive(self):
        return self._alive

    def restart(self):
        self.calls.append("restart")
        self._alive = True

    def unload(self):
        self.calls.append("unload")
        self._alive = False

    def use_cpu(self):
        self.calls.append("use_cpu")
        if not self._cpu_fallback:
            return False
        self.on_cpu = True
        return True


def make_service(engine, vision, *, free_mib=3000):
    """A Service with just the attributes the swap methods touch (no tokenizer / template / HTTP needed)."""
    svc = object.__new__(Service)
    svc.engine = engine
    svc.vision = vision
    svc.fifo = threading.Lock()
    svc.vision_swapped = False
    svc.vision_held = False
    svc.vision_no_shrink = False
    svc.vision_no_shrink_said = False
    svc.last_image_at = 0.0
    svc.vram_reserve = None
    svc.vram_reserve_asked = False
    svc.loaded = lambda: True
    svc.free_vram_mib = lambda: free_mib
    svc._vision_room_check = lambda v, note: None
    return svc


class DraftCommandProtocol(unittest.TestCase):
    def test_free_parses_answer(self):
        e = FakeEngine()
        out = e.draft_free()
        self.assertEqual(out, {"freed_mib": 912, "kind": "mtp"})
        self.assertEqual(e.proc.sent, ["DRAFT FREE\n"])

    def test_load_parses_answer(self):
        e = FakeEngine()
        out = e.draft_load()
        self.assertEqual(out["loaded"], 1)
        self.assertEqual(out["kind"], "mtp")
        self.assertEqual(out["ms"], 850)

    def test_interleaved_log_lines_ignored(self):
        e = FakeEngine()
        e.script = ["INFO something=1\n", "WARN slow\n", "SWAIT phase 5\n", "DRAFT freed_mib=900 kind=dflash2\n"]
        out = e.draft_free()
        self.assertEqual(out, {"freed_mib": 900, "kind": "dflash2"})

    def test_err_raises_valueerror(self):
        e = FakeEngine()
        e.fail_free = True
        with self.assertRaises(ValueError):
            e.draft_free()

    def test_engine_death_raises_enginedied(self):
        e = FakeEngine()
        e.script = [None]
        with self.assertRaises(EngineDied):
            e.draft_free()


class SwapOrchestration(unittest.TestCase):
    def test_can_draft_swap_gates_on_info(self):
        e = FakeEngine(draft_swap="1")
        v = FakeVision()
        svc = make_service(e, v)
        self.assertTrue(svc._can_draft_swap())
        e.info["draft_swap"] = "0"
        self.assertFalse(svc._can_draft_swap())
        e.info["draft_swap"] = "1"
        v.cpu_only = True
        self.assertFalse(svc._can_draft_swap())

    def test_swap_up_frees_drafter_then_starts_reader(self):
        e = FakeEngine()
        v = FakeVision()
        svc = make_service(e, v)
        svc._vision_swap_up()
        self.assertEqual(e.proc.sent, ["DRAFT FREE\n"])      # drafter freed BEFORE the reader starts
        self.assertEqual(v.calls, ["restart"])
        self.assertTrue(svc.vision_swapped)
        self.assertTrue(v.alive())

    def test_restore_unloads_reader_then_reloads_drafter(self):
        e = FakeEngine()
        v = FakeVision()
        svc = make_service(e, v)
        svc._vision_swap_up()
        e.proc.sent.clear()
        svc._vision_swap_restore()
        self.assertEqual(v.calls, ["restart", "unload"])    # reader down BEFORE the drafter comes back
        self.assertEqual(e.proc.sent, ["DRAFT LOAD\n"])
        self.assertFalse(svc.vision_swapped)
        self.assertFalse(v.alive())

    def test_restore_is_idempotent(self):
        e = FakeEngine()
        v = FakeVision()
        svc = make_service(e, v)
        svc._vision_swap_up()
        svc._vision_swap_restore()
        e.proc.sent.clear()
        v.calls.clear()
        svc._vision_swap_restore()                          # no swap outstanding: a no-op
        self.assertEqual(e.proc.sent, [])
        self.assertEqual(v.calls, [])

    def test_restore_after_failed_encode_still_reloads(self):
        # the buun restore guard: the drafter returns even when the encode raised
        e = FakeEngine()
        v = FakeVision()
        svc = make_service(e, v)
        svc._vision_swap_up()
        try:
            raise RuntimeError("the encoder refused the picture")
        except RuntimeError:
            pass
        finally:
            svc._vision_swap_restore()
        self.assertIn("DRAFT LOAD\n", e.proc.sent)
        self.assertFalse(svc.vision_swapped)

    def test_short_room_falls_back_to_cpu_and_restores(self):
        e = FakeEngine(freed_mib=300)
        v = FakeVision()
        svc = make_service(e, v, free_mib=400)              # 400 free < 951 the GPU reader needs
        svc._vision_swap_up()
        self.assertIn("use_cpu", v.calls)
        self.assertIn("DRAFT LOAD\n", e.proc.sent)          # drafter went straight back (CPU reader needs no VRAM)
        self.assertFalse(svc.vision_swapped)
        self.assertTrue(v.on_cpu)
        self.assertTrue(v.alive())                          # the CPU reader still started

    def test_no_cpu_fallback_tries_gpu_anyway(self):
        e = FakeEngine(freed_mib=300)
        v = FakeVision(cpu_fallback=False)
        svc = make_service(e, v, free_mib=400)
        svc._vision_swap_up()
        self.assertFalse(v.on_cpu)                            # use_cpu returned False: no CPU switch happened
        self.assertTrue(svc.vision_swapped)                 # the GPU reader is tried regardless
        self.assertIn("restart", v.calls)

    def test_engine_refusal_falls_back_to_elastic(self):
        e = FakeEngine()
        e.fail_free = True
        v = FakeVision()
        svc = make_service(e, v)
        svc._vision_swap_up()                               # DRAFT FREE refused -> elastic room check + restart
        self.assertFalse(svc.vision_swapped)
        self.assertIn("restart", v.calls)
        self.assertNotIn("DRAFT LOAD\n", e.proc.sent)       # nothing was freed, nothing to reload

    def test_vision_up_routes_to_swap_when_capable(self):
        e = FakeEngine()
        v = FakeVision()
        svc = make_service(e, v)
        svc._vision_up()
        self.assertEqual(e.proc.sent, ["DRAFT FREE\n"])     # the swap path, not the cache-shrink path
        self.assertTrue(svc.vision_swapped)

    def test_vision_up_without_capability_uses_elastic_path(self):
        e = FakeEngine(draft_swap="0")
        v = FakeVision()
        svc = make_service(e, v)
        svc._vision_up()
        self.assertNotIn("DRAFT FREE\n", e.proc.sent)       # no swap: the ordinary elastic path (no DRAFT command)
        self.assertFalse(svc.vision_swapped)

    def test_reader_start_failure_restores_drafter(self):
        e = FakeEngine()
        v = FakeVision()
        def boom():
            v.calls.append("restart")
            raise RuntimeError("the reader did not start")
        v.restart = boom
        svc = make_service(e, v)
        with self.assertRaises(EngineDied):
            svc._vision_swap_up()
        self.assertIn("DRAFT LOAD\n", e.proc.sent)          # the drafter came back despite the failed start
        self.assertFalse(svc.vision_swapped)


if __name__ == "__main__":
    unittest.main()