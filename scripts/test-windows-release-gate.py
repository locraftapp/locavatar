"""Offline contract tests for the Windows release gate (no model/GPU needed)."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

FILE = Path(__file__).with_name("verify-windows-nvidia-release.py")
spec = importlib.util.spec_from_file_location("release_gate", FILE)
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)

class ReleaseGateTests(unittest.TestCase):
    def test_installer_passes_locked_to_cargo(self):
        builder = FILE.with_name("build-windows-nvidia-installer.ps1").read_text()
        self.assertIn("--ci -- --locked", builder)

    def test_output_must_be_new_and_inside_ignored_build_tree(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            gate.validate_output(root, root / "build-win" / "release-new")
            for bad in (root, root / "outside", root / "build-win"):
                with self.assertRaises(ValueError):
                    gate.validate_output(root, bad)
            exists = root / "build-win" / "existing"
            exists.mkdir(parents=True)
            with self.assertRaises(ValueError):
                gate.validate_output(root, exists)

    def test_payload_hash_checks_every_native_binary(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            native, payload = base/"native", base/"payload"
            native.mkdir(); payload.mkdir()
            for name in gate.SIDECARS:
                (native/name).write_bytes(name.encode())
                (payload/name).write_bytes(name.encode())
            records = gate.verify_sidecars(native,payload)
            self.assertEqual(len(records),3)
            (payload/"vidu_worker.dll").write_bytes(b"stale")
            with self.assertRaises(ValueError):
                gate.verify_sidecars(native,payload)

    def test_missing_and_ambiguous_installer_are_failures(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            with self.assertRaises(ValueError): gate.only_installer(p)
            (p/"setup.exe").write_bytes(b"x")
            self.assertEqual(gate.only_installer(p).name,"setup.exe")
            (p/"stale.exe").write_bytes(b"x")
            with self.assertRaises(ValueError): gate.only_installer(p)

    def test_failed_command_never_reports_success(self):
        import sys
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            with self.assertRaises(RuntimeError):
                gate.run([sys.executable,"-c","raise SystemExit(19)"],p,{},p/"failure.log",timeout=10)
            self.assertTrue((p/"failure.log").is_file())

    def test_smoke_receipt_requires_real_idle_and_speech(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/"smoke.log"
            f.write_text("PASS: idle and speech in one native worker\n")
            with self.assertRaises(ValueError): gate.smoke_receipt(f)
            rows=[{"event":"ready","width":288,"height":512,"fps":24},
                  {"turn":"idle","frames":24,"unique_frames":24,"audible_pcm":False},
                  {"turn":"speech","frames":24,"unique_frames":24,"audible_pcm":True}]
            f.write_text("\n".join(json.dumps(x) for x in rows)+"\nPASS: idle and speech in one native worker\n")
            self.assertEqual(gate.smoke_receipt(f)["ready"]["width"],288)


    def test_moss_receipt_rejects_zero_filtered_or_skipped_tests(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/"moss.log"
            f.write_text("running 0 tests\ntest result: ok. 0 passed; 0 failed; 0 ignored;")
            with self.assertRaises(ValueError): gate.moss_receipt(f)
            name="server::portrait_regressions::native_selected_moss_voice_matches_pcm_even_with_different_engine_default"
            log="test "+name+" ... ok\ntest result: ok. 1 passed; 0 failed; 0 ignored;\n"
            f.write_text(log)
            with self.assertRaises(ValueError): gate.moss_receipt(f)
            log+='mode=voice, session requested=Some(Some("Yuewen")), synthesized=Some("Yuewen")\n'
            log+="\n".join("nonzero PCM=101" for _ in range(4))
            f.write_text(log)
            self.assertEqual(gate.moss_receipt(f)["executed"],1)

    def test_required_nanovsr_cannot_disappear_after_preflight(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/"nano.safetensors";f.write_bytes(b"weights")
            self.assertTrue(gate.should_test_nanovsr(f,True))
            f.unlink()
            self.assertFalse(gate.should_test_nanovsr(f,False))
            with self.assertRaises(ValueError):gate.should_test_nanovsr(f,True)

    def test_checkout_lock_excludes_second_gate(self):
        with tempfile.TemporaryDirectory() as d:
            lock=gate.acquire_lock(Path(d))
            with self.assertRaises(ValueError):gate.acquire_lock(Path(d))
            gate.release_lock(lock)
            gate.release_lock(gate.acquire_lock(Path(d)))

    def test_wrong_render_size_and_silent_speech_fail_receipt(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/"smoke.log"
            rows=[{"event":"ready","width":288,"height":512,"fps":24},
                  {"turn":"idle","frames":24,"unique_frames":24,"audible_pcm":False},
                  {"turn":"speech","frames":24,"unique_frames":24,"audible_pcm":True}]
            def write():f.write_text("\n".join(json.dumps(x) for x in rows)+"\nPASS: idle and speech in one native worker\n")
            write()
            with self.assertRaises(ValueError):gate.smoke_receipt(f,(576,1024))
            rows[2]["audible_pcm"]=False;write()
            with self.assertRaises(ValueError):gate.smoke_receipt(f)

    def test_nsis_only_allows_exact_single_tauri_bundle_marker_change(self):
        with tempfile.TemporaryDirectory() as d:
            a,b=Path(d)/"built.exe",Path(d)/"payload.exe"
            raw=b"MZ-prefix__TAURI_BUNDLE_TYPE_VAR_UNK-suffix"
            a.write_bytes(raw);b.write_bytes(raw.replace(b"_UNK",b"_NSS"))
            self.assertEqual(gate.verify_desktop(a,b)["normalization"],"tauri-nsis-bundle-marker")
            b.write_bytes(b.read_bytes()+b"extra")
            with self.assertRaises(ValueError):gate.verify_desktop(a,b)
            b.write_bytes(raw.replace(b"_UNK",b"_MSI"))
            with self.assertRaises(ValueError):gate.verify_desktop(a,b)
            a.write_bytes(raw+raw);b.write_bytes((raw+raw).replace(b"_UNK",b"_NSS"))
            with self.assertRaises(ValueError):gate.verify_desktop(a,b)


    def test_lock_cleanup_must_succeed_before_passed_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);lock=gate.acquire_lock(root)
            manifest=root/"receipt.json";evidence={"status":"running"}
            manifest.write_text(json.dumps(evidence))
            (lock/"unexpected").write_bytes(b"do not erase")
            with self.assertRaises(OSError):gate.complete_gate(lock,evidence,manifest)
            self.assertEqual(json.loads(manifest.read_text())["status"],"running")

if __name__ == "__main__":
    unittest.main()
