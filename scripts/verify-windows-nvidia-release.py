"""Clean Windows NVIDIA package gate. See docs/windows-release-gate.md.
Standard-library only. Run on the Windows CUDA build host, never in a user's
dirty checkout. No installer execution, no model download, no remote Git writes.
"""
import argparse
import datetime
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys

SIDECARS = ("vidu_generate.exe", "vidu_worker.dll", "vidu-tokenizer.exe")

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()

def validate_output(root, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    build = root / "build-win"
    if output == build or build not in output.parents or output.exists():
        raise ValueError("Output must be a NEW directory below this checkout's build-win")

def only_installer(folder):
    files = list(Path(folder).glob("*.exe"))
    if len(files) != 1 or files[0].stat().st_size == 0:
        raise ValueError("Expected exactly one nonempty NSIS installer, not stale artifacts")
    return files[0]

def verify_sidecars(native, packaged):
    records = {}
    for name in SIDECARS:
        a, b = Path(native)/name, Path(packaged)/name
        if not a.is_file() or not b.is_file() or sha256(a) != sha256(b):
            raise ValueError("Missing or stale packaged native binary: " + name)
        records[name] = sha256(b)
    return records


def verify_desktop(built,packaged):
    # Tauri 2.11 patches this unique marker for NSIS, then restores the Cargo
    # binary after bundling. Only that precise 3-byte change is permitted.
    a,b=Path(built).read_bytes(),Path(packaged).read_bytes()
    unknown=b"__TAURI_BUNDLE_TYPE_VAR_UNK"
    nsis=b"__TAURI_BUNDLE_TYPE_VAR_NSS"
    mode="none"
    if a!=b:
        if a.count(unknown)!=1 or b.count(nsis)!=1 or a.replace(unknown,nsis,1)!=b:
            raise ValueError("Extracted desktop executable differs beyond Tauri NSIS marker")
        mode="tauri-nsis-bundle-marker"
    return {"build_sha256":sha256(built),"payload_sha256":sha256(packaged),"normalization":mode}

def run(command, cwd, env, log, timeout=3600):
    """Capture evidence without PowerShell interpreting stderr as an exception."""
    print("RUN", Path(log).name, flush=True)
    with Path(log).open("wb") as f:
        f.write((subprocess.list2cmdline([str(x) for x in command])+"\n").encode("utf-8"))
        f.flush()
        result = subprocess.run([str(x) for x in command], cwd=cwd, env=env,
                                stdout=f, stderr=subprocess.STDOUT, timeout=timeout)
    if result.returncode:
        raise RuntimeError(f"{Path(log).name}: exit {result.returncode}; see {log}")

def acquire_lock(root):
    lock=Path(root)/"build-win/.windows-release-gate.lock"
    lock.parent.mkdir(parents=True,exist_ok=True)
    try: lock.mkdir()
    except FileExistsError:
        raise ValueError("Another gate owns this checkout (or a stale lock needs manual investigation): "+str(lock))
    (lock/"owner.json").write_text(json.dumps({"pid":os.getpid()}))
    return lock

def release_lock(lock):
    (lock/"owner.json").unlink()
    lock.rmdir()

def complete_gate(lock,evidence,manifest):
    # All build and smoke commands have finished before the success path.
    release_lock(lock)
    evidence["status"]="passed"
    evidence["finished_utc"]=datetime.datetime.now(datetime.timezone.utc).isoformat()
    Path(manifest).write_text(json.dumps(evidence,indent=2,ensure_ascii=False),encoding="utf-8")

def should_test_nanovsr(path,required):
    exists=Path(path).is_file()
    if required and not exists:
        raise ValueError("Required NanoVSR disappeared before smoke")
    return exists

def moss_receipt(log):
    text=Path(log).read_text(encoding="utf-8",errors="replace")
    name="server::portrait_regressions::native_selected_moss_voice_matches_pcm_even_with_different_engine_default"
    pcm=[int(v) for v in re.findall(r"nonzero PCM=(\d+)",text)]
    if ("test "+name+" ... ok" not in text
        or not re.search(r"test result: ok\. 1 passed; 0 failed; 0 ignored;",text)
        or len(pcm)!=4 or min(pcm)<=100
        or 'mode=voice, session requested=Some(Some("Yuewen")), synthesized=Some("Yuewen")' not in text):
        raise ValueError("MOSS test did not actually execute selected-voice inference")
    return {"test":name,"executed":1,"nonzero_pcm_samples":pcm}

def smoke_receipt(log,expected_size=(288,512)):
    text = Path(log).read_text(encoding="utf-8", errors="replace")
    rows = []
    for line in text.splitlines():
        try: rows.append(json.loads(line))
        except ValueError: pass
    ready = next((r for r in rows if isinstance(r,dict) and r.get("event")=="ready"),None)
    turns = [r for r in rows if isinstance(r,dict) and r.get("turn") in ("idle","speech")]
    if (not ready or ready.get("fps") != 24
        or (ready.get("width"),ready.get("height")) != tuple(expected_size) or len(turns) != 2
        or {r["turn"] for r in turns} != {"idle","speech"}
        or any(r.get("frames",0) != 24 or r.get("unique_frames",0) < 2
               or r.get("audible_pcm") is not (r["turn"]=="speech") for r in turns)
        or "PASS: idle and speech in one native worker" not in text):
        raise ValueError("Incomplete real worker smoke evidence: "+str(log))
    return {"ready":ready,"turns":turns}

def git(root, *args):
    return subprocess.check_output(["git","-C",str(root),*args],text=True).strip()

def ps_command(script, *args):
    return ["powershell.exe","-NoLogo","-NoProfile","-NonInteractive",
            "-ExecutionPolicy","Bypass","-File",str(script),*map(str,args)]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("libtorch-root","cudnn-root","ffmpeg-root","cuda-root","model-root",
                 "ort-lib","sevenzip","vsdevcmd","output"):
        p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--cuda-allow-unsupported-compiler",action="store_true",
                   help="Explicit lab opt-in only for CUDA 12.4 + newer VS toolset")
    p.add_argument("--require-nanovsr",action="store_true")
    a=p.parse_args()
    if os.name != "nt": p.error("Run on the Windows build host")
    root=Path(__file__).resolve().parents[1]
    validate_output(root,a.output)
    if git(root,"status","--porcelain=v1","--untracked-files=all"):
        p.error("Commit or isolate all changes first; gate requires a clean source revision")
    if subprocess.run(["git","-C",str(root),"check-ignore","--quiet",str(a.output)]).returncode:
        p.error("Output must be git-ignored")
    for name in ("libtorch_root","cudnn_root","ffmpeg_root","cuda_root","model_root","ort_lib"):
        if not getattr(a,name).is_dir(): p.error("Missing "+name)
    for name in ("sevenzip","vsdevcmd"):
        if not getattr(a,name).is_file(): p.error("Missing "+name)
    nano=a.model_root/"upscale_models/nanovsr_644k_x4.safetensors"
    if a.require_nanovsr and not nano.is_file(): p.error("Required NanoVSR is missing")
    out=a.output.resolve();out.mkdir(parents=True)
    evidence={"status":"running","source_commit":git(root,"rev-parse","HEAD"),
              "started_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "scope":"clean-build + actual NSIS payload + native RTX idle/speech",
              "excluded":["interactive GUI acceptance","NSIS install/upgrade/uninstall",
                          "physical microphone","all resolutions","visual jitter/lip quality",
                          "GUI MP4 export","RTX5090/AMD","distribution licensing approval"]}
    manifest=out/"release-manifest.json"
    def save():manifest.write_text(json.dumps(evidence,indent=2,ensure_ascii=False),encoding="utf-8")
    save()
    lock=None
    try:
        lock=acquire_lock(root)
        # Import only toolchain environment, retaining the user environment outside this process.
        setup=out/"vs-env.cmd"
        setup.write_text('@echo off\ncall "'+str(a.vsdevcmd)+'" -arch=x64 -host_arch=x64 >nul\nif errorlevel 1 exit /b 1\nset\n',encoding="ascii")
        raw=subprocess.check_output([os.environ["COMSPEC"],"/d","/c",str(setup)],text=True)
        env=os.environ.copy()
        for line in raw.splitlines():
            if "=" in line and not line.startswith("="):
                k,v=line.split("=",1);env[k.upper()]=v
        env["ORT_LIB_LOCATION"]=str(a.ort_lib.resolve())
        env["CARGO_NET_OFFLINE"]="true"
        env["CARGO_TARGET_DIR"]=str(out/"cargo")
        env["LOCAVATAR_TEST_MOSS_DIR"]=str(a.model_root/"tts/moss-tts-nano-onnx")
        # Never race another user's live avatar process.
        run(["powershell.exe","-NoProfile","-Command",
             "if(Get-Process locavatar-desktop,vidu_generate -ErrorAction SilentlyContinue){exit 3}"],
            root,env,out/"00-process-guard.log",30)
        run([sys.executable,root/"scripts/test-windows-release-gate.py"],
            root,env,out/"01-gate-tests.log",60)
        native=out/"native"
        cmake=shutil.which("cmake",path=env["PATH"])
        if not cmake:raise ValueError("CMake missing from VS environment")
        configure=[cmake,"-S",root,"-B",native,"-G","Ninja","-DCMAKE_BUILD_TYPE=Release",
                   "-DLOCAVATAR_BACKEND=nvidia","-DCMAKE_CUDA_ARCHITECTURES=89",
                   "-DCMAKE_CUDA_COMPILER="+str(a.cuda_root/"bin/nvcc.exe"),
                   "-DLOCAVATAR_LIBTORCH_ROOT="+str(a.libtorch_root),
                   "-DLOCAVATAR_CUDNN_ROOT="+str(a.cudnn_root)]
        if a.cuda_allow_unsupported_compiler:configure+=["-DCMAKE_CUDA_FLAGS=-allow-unsupported-compiler"]
        run(configure,root,env,out/"02-cmake.log")
        run([cmake,"--build",native,"--target","vidu_generate","-j","6"],root,env,out/"03-native.log")
        desktop=root/"apps/desktop"
        npm=shutil.which("npm.cmd",path=env["PATH"])
        if not npm:raise ValueError("npm.cmd missing from PATH")
        run([env["COMSPEC"],"/d","/c",npm,"ci","--offline","--no-audit","--no-fund"],
            desktop,env,out/"04-npm-ci.log")
        run(["node","--test","tests/startup-preview.test.mjs"],desktop,env,out/"05-frontend-tests.log")
        cargo=shutil.which("cargo",path=env["PATH"])
        if not cargo:raise ValueError("Cargo missing from PATH")
        base=[cargo,"test","--manifest-path",desktop/"src-tauri/Cargo.toml","--release","--locked","--offline","--lib"]
        run(base,root,env,out/"06-rust-tests.log")
        run(base+["native_selected_moss_voice_matches_pcm_even_with_different_engine_default","--","--ignored","--nocapture"],
            root,env,out/"07-real-moss-voice.log")
        evidence["selected_voice_smoke"]=moss_receipt(out/"07-real-moss-voice.log")
        run(ps_command(root/"scripts/test-windows-nvidia-runtime.ps1"),root,env,out/"08-runtime-tests.log")
        run(ps_command(root/"scripts/build-windows-nvidia-installer.ps1",
                       "-EngineDirectory",native/"bin","-CargoTargetDirectory",out/"cargo"),
            root,env,out/"09-installer.log")
        setup=only_installer(out/"cargo/release/bundle/nsis")
        artifacts=out/"artifacts";artifacts.mkdir()
        shutil.copy2(setup,artifacts/setup.name)
        run(ps_command(root/"scripts/build-windows-nvidia-runtime.ps1",
                       "-LibTorchRoot",a.libtorch_root,"-FFmpegRoot",a.ffmpeg_root,
                       "-OutputDirectory",artifacts),root,env,out/"10-runtime-zip.log")
        archive=artifacts/"LocAvatar-NVIDIA-Runtime-cu124.zip"
        payload=out/"payload"
        run([a.sevenzip,"x",artifacts/setup.name,"-o"+str(payload),"-y"],root,env,out/"11-extract.log")
        evidence["sidecar_sha256"]=verify_sidecars(native/"bin",payload/"resources/win-nvidia")
        evidence["desktop_payload"]=verify_desktop(out/"cargo/release/locavatar-desktop.exe",payload/"locavatar-desktop.exe")
        run(ps_command(root/"scripts/Install-LocAvatar-NVIDIA-Runtime.ps1",
                       "-InstallDirectory",payload,"-Archive",archive,"-ArchiveSha256",sha256(archive)),
            root,env,out/"12-runtime-install.log")
        expected=set(SIDECARS)|{"LICENSE","NOTICE","THIRD_PARTY_NOTICES.md","Verify-LocAvatar-Models.ps1"}
        # Runtime installer adds its allowlisted files after NSIS extraction.
        receipt=json.loads((payload/"resources/win-nvidia/.locavatar-runtime-files.json").read_text(encoding="utf-8-sig"))
        expected.update(f["name"] for f in receipt)
        expected.add(".locavatar-runtime-files.json")
        actual={f.name for f in (payload/"resources/win-nvidia").iterdir()}
        if actual!=expected:raise ValueError("Unexpected or missing extracted payload resources")
        for name in ("model-manifest.json","portrait.png"):
            if sha256(payload/"resources"/name)!=sha256(desktop/"src-tauri/resources"/name):
                raise ValueError("Packaged model manifest/portrait mismatch: "+name)
        def idle_gpu_guard(label):
            run(["powershell.exe","-NoProfile","-Command",
                 "if(Get-Process locavatar-desktop,vidu_generate -ErrorAction SilentlyContinue){exit 3}"],
                root,env,out/label,30)
        idle_gpu_guard("12a-process-guard.log")
        clean=env.copy()
        clean["PATH"]=str(payload/"resources/win-nvidia")+";"+os.environ["SystemRoot"]+r"\System32;"+os.environ["SystemRoot"]
        for key in list(clean):
            if key.startswith("LOCAVATAR_"):clean.pop(key)
        smoke=[sys.executable,root/"scripts/smoke-live-worker.py",
               "--engine",payload/"resources/win-nvidia/vidu_generate.exe","--model-root",a.model_root,
               "--image",payload/"resources/portrait.png","--avatar-size","288","512",
               "--duration","1","--timeout","600"]
        run(smoke+["--capture",out/"capture-native"],root,clean,out/"13-packaged-native.log",660)
        evidence["native_smoke"]=smoke_receipt(out/"13-packaged-native.log")
        if should_test_nanovsr(nano,a.require_nanovsr):
            idle_gpu_guard("13a-process-guard.log")
            run(smoke+["--nanovsr",nano],root,clean,out/"14-packaged-nanovsr.log",660)
            evidence["nanovsr_smoke"]=smoke_receipt(out/"14-packaged-nanovsr.log",(576,1024))
        else:evidence["nanovsr_smoke"]="not tested: optional local weights absent"
        for name in ("Install-LocAvatar-NVIDIA.ps1","Install-LocAvatar-NVIDIA-Runtime.ps1",
                     "Remove-LocAvatar-NVIDIA-Runtime.ps1","Verify-LocAvatar-Models.ps1"):
            shutil.copy2(root/"scripts"/name,artifacts/name)
        evidence["artifacts"]=[{"file":str(x.relative_to(out)),"bytes":x.stat().st_size,"sha256":sha256(x)}
                               for x in [*sorted(artifacts.iterdir()),payload/"locavatar-desktop.exe"] if x.is_file()]
        if git(root,"rev-parse","HEAD")!=evidence["source_commit"] or git(root,"status","--porcelain=v1","--untracked-files=all"):
            raise ValueError("Source revision changed during release gate")
        complete_gate(lock,evidence,manifest)
        lock=None
        print("PASS: packaging/native gate only; see excluded acceptance items in",manifest)
        return 0
    except Exception as exc:
        evidence["status"]="failed";evidence["error"]=str(exc);save()
        print("FAIL:",exc,file=sys.stderr)
        return 1
    # On failure/timeout/interruption retain the lock. Descendant Windows build
    # processes may survive a timed-out direct subprocess: investigate manually.

if __name__=="__main__":
    sys.exit(main())
