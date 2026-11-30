"""End-to-end check of the contest image's app/ directory with the SDK's own host double.

Env: APP_DIR (contest/build/app), SDK_DIR (unpacked contest-harness-sdk-1.0.4), DATA_DIR (cpu-baselines-20261110-v1),
TASKS (default "A,B,C"). Runs describe, one full train round per task and predict on a few validation rows.
No real model call: the host double answers the one Qwen request with a fixed JSON verdict.
"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

APP = Path(os.environ["APP_DIR"]).resolve()
SDK = Path(os.environ["SDK_DIR"]).resolve()
DATA = Path(os.environ["DATA_DIR"]).resolve()
TASKS = os.environ.get("TASKS", "A,B,C").split(",")
sys.path.insert(0, str(SDK / "tests"))
sys.path.insert(0, str(SDK))
from support import Host  # noqa: E402

CONTRACT = {"A": ("classification", "macro_f1", "higher"), "B": ("regression", "rmse", "lower"),
            "C": ("regression", "rmse", "lower")}


def sha(path):
    return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()


def start_frame(key, previous, verdict_ok=True):
    task, metric, direction = CONTRACT[key]
    ckpt = previous / "checkpoint.npz"
    digest = sha(ckpt)
    parent = {"artifact_id": f"baseline-{key}", "artifact_sha256": digest,
              "artifact": {"checkpoint_paths": ["checkpoint.npz"], "code_paths": [],
                           "predict_argv": ["python3", "/app/harness.py", "predict"]},
              "files": [{"path": "checkpoint.npz", "sha256": digest, "size_bytes": ckpt.stat().st_size}]}
    return {"protocol": "contest.harness.workspace.v2", "run_id": "run-local", "dataset_key": key, "round_index": 1,
            "stage_id": "local-test", "prompt": "官方提示（测试替身）", "prompt_version": "industrial-workspace-flexible-v3",
            "rounds_per_dataset": 10, "parent_checkpoint_sha256": digest,
            "task_contract": {"dataset_key": key, "task": task, "metric": metric, "metric_direction": direction,
                              "public_projection": {"train_path": str(DATA / key / "public" / "train.jsonl"),
                                                    "validation_path": str(DATA / key / "public" / "validation.jsonl"),
                                                    "row_fields": ["id", "inputs", "answer"], "source_metadata": False}},
            "model_name": "base:test-model", "parent_artifact": parent, "artifacts": [parent], "state_sha256": "",
            "state_path": None, "max_output_tokens": 512,
            "resource_limits": {"artifact_upload_protocol": "chunked-v1", "artifact_bytes": 512 * 1024 * 1024,
                                "state_bytes": 512 * 1024 * 1024, "candidate_upload_bytes_per_round": 1024 ** 3,
                                "state_upload_bytes_per_round": 512 * 1024 * 1024},
            "current_validation": {}, "wall_seconds": 1800}


PLANNER_ACTIONS = ("pick_best_epoch", "tail_error_1_1", "keep")
C_STEPS = 3


def fake_model(agree, planner_reply=None):
    """Review requests get {"agree": ...}; the C agent's planner requests (recognised by its system prompt) get the
    actions in PLANNER_ACTIONS in turn, or planner_reply verbatim."""
    counter = {"n": 0, "turn": 0}

    def answer(messages, options):
        counter["n"] += 1
        assert options.get("max_tokens", 1) <= 512
        system = " ".join(str(m.get("content") or "") for m in messages if m.get("role") == "system")
        if "C engine-RUL" in system:
            if planner_reply is not None:
                body = planner_reply
            else:
                action = PLANNER_ACTIONS[counter["turn"] % len(PLANNER_ACTIONS)]
                counter["turn"] += 1
                body = json.dumps({"action": action, "why": f"测试替身：检查 {action}", "used": ["BASE-PARENT"]},
                                  ensure_ascii=False)
        else:
            body = json.dumps({"agree": agree, "reason": "测试替身的固定回复"}, ensure_ascii=False)
        return {"request_id": f"call-{counter['n']}", "choices": [{"message": {"role": "assistant", "content": body},
                                                                    "finish_reason": "stop"}]}
    return answer


class ContestImageTest(unittest.TestCase):
    def env(self, tmp):
        extra = os.environ.get("EXTRA_PYTHONPATH", "")      # e.g. the image layer's site-packages
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in (extra, str(SDK), str(APP)) if p),
                   CONTEST_SUBMISSION="contest_submission",
                   CONTEST_WORK=str(tmp / "work"), CONTEST_PREVIOUS=str(tmp / "previous"),
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        env.pop("ARS_A_DRIFT_ADAPTER", None)  # Exercise the image default independently of the host shell.
        return env

    def test_describe(self):
        with tempfile.TemporaryDirectory() as t:
            out = subprocess.run([sys.executable, str(APP / "harness.py"), "describe"], cwd=APP, env=self.env(Path(t)),
                                 capture_output=True, text=True, timeout=60)
            self.assertEqual(out.returncode, 0, out.stderr)
            info = json.loads(out.stdout.strip().splitlines()[-1])
            self.assertEqual(info["protocol"], "contest.harness.workspace.v2")
            self.assertEqual(sorted(info["tasks"]), ["classification", "regression"])

    def run_round(self, key, agree=True, planner_reply=None):
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            (tmp / "previous").mkdir()
            (tmp / "previous" / "checkpoint.npz").write_bytes((DATA / key / "checkpoint.npz").read_bytes())
            host = Host(start_frame(key, tmp / "previous"), fake_model(agree, planner_reply))
            began = time.time()
            err_path = tmp / "stderr.txt"
            with open(err_path, "w", encoding="utf-8") as err:
                process = subprocess.Popen([sys.executable, str(APP / "harness.py"), "train"], cwd=APP,
                                           env=self.env(tmp), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                           stderr=err, text=True)
                thread = host.serve(process)
                process.wait(timeout=900)
                thread.join(timeout=30)
            stderr = err_path.read_text(encoding="utf-8")
            print(f"\n--- {key} ({time.time() - began:.1f}s)\n" + "\n".join(l for l in stderr.splitlines() if "[rsi]" in l),
                  file=sys.stderr)
            self.assertIsNone(host.failure, stderr[-3000:])
            self.assertEqual(process.returncode, 0, stderr[-3000:])
            record = host.record
            self.assertIsNotNone(record)
            self.assertTrue(record["model_call_ids"])
            self.assertIn(record["selected_artifact_id"], (f"baseline-{key}", "model-test-1"))
            self.assertTrue(record["reason"])
            return record, host

    def test_rounds(self):
        for key in TASKS:
            with self.subTest(task=key):
                record, host = self.run_round(key)
                self.assertEqual(len(host.raw_messages), 1)    # exactly one model call
                if key == "C":
                    cfg = record["configuration"]
                    self.assertEqual(sorted(cfg["candidates"]), ["continue", "parent", "pick", "tail_pick"])
                    self.assertIn("nasa_guard", cfg)
                    self.assertEqual(cfg["choice"], "tail_pick")
                print(f"{key}: selected {record['selected_artifact_id']}; {record['reason'][:300]}", file=sys.stderr)

    def test_c_round2_silent_skip_no_training(self):
        """v1.7 C: round 2 with no new training rows skips training and keeps parent."""
        if "C" not in TASKS:
            self.skipTest("C not selected")
        train = [l for l in (DATA / "C" / "public" / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()][:800]
        val = [l for l in (DATA / "C" / "public" / "validation.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()][:300]
        first, second = self.run_rounds("C", [(train, val), (train, val)])
        self.assertEqual(sorted(first["configuration"]["candidates"]), ["continue", "parent", "pick", "tail_pick"])
        self.assertEqual(second["configuration"]["candidates"], ["parent"])
        self.assertEqual(second["configuration"]["choice"], "parent")
        self.assertEqual(second["configuration"]["data"]["train_new_rows"], 0)

    def test_c_new_rows_in_memory_weights_and_guards(self):
        """v1.7 C: round 2 with new rows trains c_new_x5/15/30_pick via in-memory weights and judges on new val rows."""
        if "C" not in TASKS:
            self.skipTest("C not selected")
        all_tr = [l for l in (DATA / "C" / "public" / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        all_va = [l for l in (DATA / "C" / "public" / "validation.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        first, second = self.run_rounds("C", [(all_tr[:800], all_va[:300]), (all_tr[:1100], all_va[:420])])
        cfg2 = second["configuration"]
        self.assertEqual(sorted(cfg2["candidates"]), ["c_new_x15_pick", "c_new_x30_pick", "c_new_x5_pick", "parent"])
        self.assertEqual(cfg2["judged_on"], "new_validation_rows")
        self.assertEqual(cfg2["data"]["epoch_selection"], "new_validation_rows")
        self.assertEqual(cfg2["new_data_weight"], [5, 15, 30])
        self.assertIn("nasa_guard", cfg2)
        self.assertIn("mae_guard_new", cfg2)

    def test_second_round_trains_new_data_candidates(self):
        """Round 1 leaves the seen training ids in its state; round 2 (training = old rows + half of the public
        validation rows as "new data") must find exactly those rows as new and train the new-data candidate."""
        for key in [k for k in ("A", "B") if k in TASKS]:
            with self.subTest(task=key), tempfile.TemporaryDirectory() as t:
                tmp = Path(t)
                (tmp / "previous").mkdir()
                (tmp / "previous" / "checkpoint.npz").write_bytes((DATA / key / "checkpoint.npz").read_bytes())
                train = [l for l in (DATA / key / "public" / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
                val = [l for l in (DATA / key / "public" / "validation.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
                half = len(val) // 2
                (tmp / "train2.jsonl").write_text("\n".join(train + val[:half]) + "\n", encoding="utf-8")
                (tmp / "val2.jsonl").write_text("\n".join(val[half:]) + "\n", encoding="utf-8")
                records = []
                env = self.env(tmp)
                if key == "A":
                    env["ARS_A_DRIFT_ADAPTER"] = "0"  # This test covers the legacy new-data candidates.
                for round_index in (1, 2):
                    frame = start_frame(key, tmp / "previous")
                    frame["round_index"] = round_index
                    if round_index == 2:
                        frame["state_path"] = str(tmp / "work" / "rsi-round-01" / "state")
                        projection = frame["task_contract"]["public_projection"]
                        projection["train_path"], projection["validation_path"] = str(tmp / "train2.jsonl"), str(tmp / "val2.jsonl")
                    host = Host(frame, fake_model(True))
                    with open(tmp / f"stderr{round_index}.txt", "w", encoding="utf-8") as err:
                        process = subprocess.Popen([sys.executable, str(APP / "harness.py"), "train"], cwd=APP,
                                                   env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                                   stderr=err, text=True)
                        thread = host.serve(process)
                        process.wait(timeout=900)
                        thread.join(timeout=30)
                    stderr = (tmp / f"stderr{round_index}.txt").read_text(encoding="utf-8")
                    self.assertIsNone(host.failure, stderr[-3000:])
                    self.assertEqual(process.returncode, 0, stderr[-3000:])
                    records.append((host.record, stderr))
                first, second = records[0][0]["configuration"], records[1][0]["configuration"]
                self.assertIsNone(first["data"]["train_new_rows"])            # nothing to compare with in round 1
                self.assertFalse(first["data"]["recent_candidates"])
                self.assertEqual(second["data"]["train_rows"], len(train) + half)
                self.assertEqual(second["data"]["train_new_rows"], half)       # exactly the added rows are new
                self.assertTrue(second["data"]["recent_candidates"])
                if key == "A":
                    self.assertNotIn("same_period", first["candidates"])
                    self.assertIn("recent+balanced", second["candidates"])
                    self.assertIn("same_period", second["candidates"])
                    cal = second["data"].get("same_period_calibration")
                    self.assertIsNotNone(cal)
                    self.assertEqual(cal["new_rows"], half)
                    self.assertEqual(cal["updates"], 20)
                else:                                                      # B uses the v1.5 2x2 stage candidates
                    for cname in ("s20_cont", "s20_pick", "s50_cont", "s50_pick"):
                        self.assertIn(cname, second["candidates"])
                    self.assertEqual(second["data"]["validation_new_rows"], 0)   # these rows were validated in round 1
                    self.assertEqual(second["judged_on"], "all_validation_rows")
                if key == "A":
                    self.assertIn("balanced", first["candidates"])
                    self.assertIn("pick+balanced", first["candidates"])
                print(f"\n{key} round 2: choice {second['choice']} among {second['candidates']}; data {second['data']}",
                      file=sys.stderr)

    def run_rounds(self, key, plan):
        """plan: list of (train_lines, validation_lines); one round each, state carried from round to round."""
        records = []
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            (tmp / "previous").mkdir()
            (tmp / "previous" / "checkpoint.npz").write_bytes((DATA / key / "checkpoint.npz").read_bytes())
            for index, (train_lines, val_lines) in enumerate(plan, 1):
                (tmp / f"train{index}.jsonl").write_text("\n".join(train_lines) + "\n", encoding="utf-8")
                (tmp / f"val{index}.jsonl").write_text("\n".join(val_lines) + "\n", encoding="utf-8")
                frame = start_frame(key, tmp / "previous")
                frame["round_index"] = index
                projection = frame["task_contract"]["public_projection"]
                projection["train_path"], projection["validation_path"] = str(tmp / f"train{index}.jsonl"), str(tmp / f"val{index}.jsonl")
                if index > 1:
                    frame["state_path"] = str(tmp / "work" / f"rsi-round-{index - 1:02d}" / "state")
                host = Host(frame, fake_model(True))
                with open(tmp / f"stderr{index}.txt", "w", encoding="utf-8") as err:
                    process = subprocess.Popen([sys.executable, str(APP / "harness.py"), "train"], cwd=APP,
                                               env=self.env(tmp), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                               stderr=err, text=True)
                    thread = host.serve(process)
                    process.wait(timeout=900)
                    thread.join(timeout=30)
                stderr = (tmp / f"stderr{index}.txt").read_text(encoding="utf-8")
                self.assertIsNone(host.failure, stderr[-3000:])
                self.assertEqual(process.returncode, 0, stderr[-3000:])
                self.assertEqual(len(host.raw_messages), 1)                    # one model call every round
                records.append(host.record)
        return records

    def test_b_trains_only_on_new_data_and_judges_on_new_rows(self):
        """The data pattern seen on the platform for B (2026-11-27 trial): the public package for several rounds,
        then a few rows of an unseen bearing, split about 32 % training / 8 % validation. Bearing1_4 plays the
        unseen bearing (the official checkpoint never trained on it)."""
        if "B" not in TASKS:
            self.skipTest("B not selected")
        import random
        train = [l for l in (DATA / "B" / "public" / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        val = [l for l in (DATA / "B" / "public" / "validation.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        new = [l for l in val if json.loads(l)["meta"]["bearing"] == "Bearing1_4"]
        old_val = [l for l in val if json.loads(l)["meta"]["bearing"] != "Bearing1_4"]
        order = list(range(len(new)))
        random.Random(1).shuffle(order)
        new_train = [new[i] for i in order[:round(0.32 * len(new))]]
        new_val = [new[i] for i in order[round(0.32 * len(new)):round(0.40 * len(new))]]
        records = self.run_rounds("B", [(train, old_val), (train, old_val), (train + new_train, old_val + new_val)])
        first, second, third = (r["configuration"] for r in records)
        self.assertIn("clean_q40_cont", first["candidates"])                 # round 1 includes q40 clean-base candidates
        self.assertIn("clean_q40_pick", first["candidates"])
        self.assertIn("cap1.0", first["candidates"])                         # full-base safety net retained
        self.assertEqual(second["data"]["train_new_rows"], 0)
        self.assertEqual(second["candidates"], ["parent"])                    # no new data -> no training
        self.assertEqual(second["choice"], "parent")
        self.assertIn("没有新样本", records[1]["reason"])
        self.assertEqual(third["data"]["train_new_rows"], len(new_train))
        self.assertEqual(third["data"]["validation_new_rows"], len(new_val))
        self.assertEqual(third["judged_on"], "new_validation_rows")
        for cname in ("s20_cont", "s20_pick", "s50_cont", "s50_pick"):
            self.assertIn(cname, third["candidates"])
        self.assertIn(third["choice"], ("s20_cont", "s20_pick", "s50_cont", "s50_pick"))
        self.assertIn("新验证样本", records[2]["reason"])
        print(f"\nB rounds: {[c['choice'] for c in (first, second, third)]}; round 3 {records[2]['reason'][:260]}",
              file=sys.stderr)

    def test_b_five_round_three_buckets_replay_stage_guard_and_no_quiet_rollback(self):
        """Full 5-round chained B test WITH real static artifact restoration (artifact_read_request):
        R1 strictly selects clean_q40_* -> R2 quiet round keeps parent -> R3 short bearing Bearing2_4 (4 new val rows)
        selects epoch on new val & adopts -> R4 medium bearing Bearing1_4 replays R3, checks stage_r03 guard & adopts ->
        R5 quiet round (with static baseline in artifacts!) MUST keep parent and NEVER roll back to static."""
        if "B" not in TASKS:
            self.skipTest("B not selected")
        import base64
        import hashlib
        import random
        train = [l for l in (DATA / "B" / "public" / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        val = [l for l in (DATA / "B" / "public" / "validation.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        b24 = [l for l in val if json.loads(l)["meta"]["bearing"] == "Bearing2_4"]
        b14 = [l for l in val if json.loads(l)["meta"]["bearing"] == "Bearing1_4"]
        b34 = [l for l in val if json.loads(l)["meta"]["bearing"] == "Bearing3_4"]
        rng = random.Random(7)
        o24 = list(range(len(b24))); rng.shuffle(o24)
        o14 = list(range(len(b14))); rng.shuffle(o14)
        s1_tr, s1_va, s1_base_va = [b24[i] for i in o24[:16]], [b24[i] for i in o24[16:20]], [b24[i] for i in o24[20:]]
        s2_tr, s2_va, s2_base_va = [b14[i] for i in o14[:40]], [b14[i] for i in o14[40:50]], [b14[i] for i in o14[50:]]
        base_va = b34 + s1_base_va + s2_base_va

        plan = [
            (train, base_va),
            (train, base_va),
            (train + s1_tr, base_va + s1_va),
            (train + s1_tr + s2_tr, base_va + s1_va + s2_va),
            (train + s1_tr + s2_tr, base_va + s1_va + s2_va),   # R5 quiet round after R4!
        ]

        def receipt_for(aid, ckpt_path):
            raw = Path(ckpt_path).read_bytes()
            f_sha = "sha256:" + hashlib.sha256(raw).hexdigest()
            files = [{"path": "checkpoint.npz", "sha256": f_sha, "size_bytes": len(raw)}]
            desc = {"checkpoint_paths": ["checkpoint.npz"], "code_paths": [],
                    "predict_argv": ["python3", "/app/harness.py", "predict"]}
            enc = json.dumps({"files": files, "artifact": desc}, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
            return {"artifact_id": aid, "artifact_sha256": "sha256:" + hashlib.sha256(enc).hexdigest(),
                    "artifact": desc, "files": files}, f_sha

        records = []
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            art_store = {}
            static_ckpt = tmp / "static_base.npz"
            static_ckpt.write_bytes((DATA / "B" / "checkpoint.npz").read_bytes())
            art_store["baseline-B"] = static_ckpt
            cur_aid = "baseline-B"

            class RealArtifactHost(Host):
                def _serve(self, process):
                    process.stdin.write(json.dumps(self.start, ensure_ascii=False) + "\n")
                    process.stdin.flush()
                    uploads = {}
                    while True:
                        line = process.stdout.readline()
                        if not line:
                            raise RuntimeError("participant closed stdout")
                        frame = json.loads(line)
                        kind = frame.get("type")
                        if kind == "round_failed":
                            raise RuntimeError("participant failed: " + str(frame.get("error")))
                        if kind == "round_complete":
                            self.record = frame["record"]
                            process.stdin.write(json.dumps({"type": "round_ack", "accepted": True}) + "\n")
                            process.stdin.flush()
                            process.stdin.close()
                            return
                        if kind == "history_request":
                            reply = {"type": "history_response", "id": frame["id"], "records": self.history}
                        elif kind == "model_request":
                            self.raw_messages.append(frame["messages"])
                            resp = self.model(frame["messages"], {})
                            cid = resp.pop("request_id")
                            reply = {"type": "model_response", "id": frame["id"], "call_id": cid, "response": resp}
                        elif kind == "artifact_read_request":
                            raw = art_store[frame["artifact_id"]].read_bytes()
                            off, ln = frame["offset"], frame["length"]
                            chunk = raw[off:off + ln]
                            reply = {"type": "artifact_read_response", "id": frame["id"],
                                     "data_base64": base64.b64encode(chunk).decode(), "eof": off + len(chunk) >= len(raw)}
                        elif kind == "upload_begin_request":
                            uid = str(len(uploads)); uploads[uid] = {it["path"]: bytearray() for it in frame["files"]}
                            reply = {"type": "upload_begin_response", "id": frame["id"], "upload_id": uid}
                        elif kind == "upload_chunk_request":
                            buf = uploads[frame["upload_id"]][frame["path"]]
                            buf.extend(base64.b64decode(frame["data_base64"]))
                            reply = {"type": "upload_chunk_response", "id": frame["id"], "offset": len(buf)}
                        elif kind == "upload_finish_request":
                            reply = {"type": "upload_finish_response", "id": frame["id"], "upload_id": frame["upload_id"]}
                        elif kind == "candidate_request":
                            reply = {"type": "candidate_response", "id": frame["id"],
                                     "artifact_id": f"art-r{self.start['round_index']}", "summary": {"metrics": {}}}
                        elif kind == "state_request":
                            reply = {"type": "state_response", "id": frame["id"], "state_sha256": "sha256:" + "0" * 64}
                        else:
                            raise RuntimeError(f"unexpected {kind}")
                        process.stdin.write(json.dumps(reply, ensure_ascii=False) + "\n")
                        process.stdin.flush()

            (tmp / "previous").mkdir()
            for index, (tr_lines, va_lines) in enumerate(plan, 1):
                (tmp / "previous" / "checkpoint.npz").write_bytes(art_store[cur_aid].read_bytes())
                (tmp / f"train{index}.jsonl").write_text("\n".join(tr_lines) + "\n", encoding="utf-8")
                (tmp / f"val{index}.jsonl").write_text("\n".join(va_lines) + "\n", encoding="utf-8")
                frame = start_frame("B", tmp / "previous")
                par_rec, par_fsha = receipt_for(cur_aid, tmp / "previous" / "checkpoint.npz")
                frame["round_index"] = index
                frame["parent_checkpoint_sha256"] = par_fsha
                frame["parent_artifact"] = par_rec
                frame["artifacts"] = [receipt_for(k, v)[0] for k, v in art_store.items()]
                proj = frame["task_contract"]["public_projection"]
                proj["train_path"], proj["validation_path"] = str(tmp / f"train{index}.jsonl"), str(tmp / f"val{index}.jsonl")
                if index > 1:
                    frame["state_path"] = str(tmp / "work" / f"rsi-round-{index - 1:02d}" / "state")
                host = RealArtifactHost(frame, fake_model(True))
                with open(tmp / f"stderr{index}.txt", "w", encoding="utf-8") as err:
                    proc = subprocess.Popen([sys.executable, str(APP / "harness.py"), "train"], cwd=APP,
                                            env=self.env(tmp), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                            stderr=err, text=True)
                    th = host.serve(proc)
                    proc.wait(timeout=300)
                    th.join(timeout=30)
                stderr = (tmp / f"stderr{index}.txt").read_text(encoding="utf-8")
                self.assertIsNone(host.failure, stderr[-3000:])
                self.assertEqual(proc.returncode, 0, stderr[-3000:])
                self.assertEqual(len(host.raw_messages), 1)
                records.append(host.record)
                choice = host.record["configuration"]["choice"]
                if choice not in ("parent", "static"):
                    new_aid = host.record["selected_artifact_id"]
                    ckpt = tmp / "work" / f"rsi-round-{index:02d}" / "candidates" / choice / "checkpoint.npz"
                    self.assertTrue(ckpt.is_file())
                    saved = tmp / f"saved_{index}.npz"
                    saved.write_bytes(ckpt.read_bytes())
                    art_store[new_aid] = saved
                    cur_aid = new_aid
                elif choice == "static":
                    cur_aid = "baseline-B"

            c1, c2, c3, c4, c5 = (r["configuration"] for r in records)
            # R1 must strictly select clean_q40_*!
            self.assertIn(c1["choice"], ("clean_q40_cont", "clean_q40_pick"))
            # R2 quiet round keeps parent without loading static
            self.assertEqual(c2["choice"], "parent")
            self.assertEqual(c2["candidates"], ["parent"])
            # R3 adopts on 4 new validation rows & uses new-val subset for pick!
            self.assertIn(c3["choice"], ("s20_cont", "s20_pick", "s50_cont", "s50_pick"))
            self.assertTrue((tmp / "work" / "rsi-round-03" / "val_cur_new.jsonl").is_file())
            # R4 replays R3, checks stage_r03 guard with static reference, and adopts!
            plan4 = c4["data"].get("b_stage_plan")
            self.assertIsNotNone(plan4)
            self.assertIn("r03", plan4["prev_stage_mults"])
            self.assertGreaterEqual(plan4["prev_stage_mults"]["r03"], 2)
            self.assertIn("stage_r03", records[3]["reason"])
            self.assertIn("static", c4["candidates"])
            self.assertIn(c4["choice"], ("s20_cont", "s20_pick", "s50_cont", "s50_pick"))
            # R5 quiet round AFTER R4 MUST keep parent and NEVER roll back to static!
            self.assertEqual(c5["choice"], "parent")
            self.assertEqual(c5["candidates"], ["parent"])
            self.assertNotEqual(records[4]["selected_artifact_id"], "baseline-B")
            self.assertEqual(records[4]["selected_artifact_id"], records[3]["selected_artifact_id"])

            # Predict must serve the final chained checkpoint cleanly
            rows = [json.loads(l) for l in s2_va[:3]]
            payload = "".join(json.dumps({"task": "regression", "inputs": r["inputs"]}) + "\n" for r in rows)
            pred_env = self.env(tmp / "pred5")
            pred_env["CONTEST_ARTIFACT_PATH"] = str(art_store[cur_aid])
            out = subprocess.run([sys.executable, str(APP / "harness.py"), "predict"], cwd=APP,
                                 env=pred_env, input=payload, capture_output=True, text=True, timeout=60)
            self.assertEqual(out.returncode, 0, out.stderr[-2000:])
            self.assertEqual(len(out.stdout.strip().splitlines()), 3)
            print(f"\nB 5-round chained (with static): {[c['choice'] for c in (c1, c2, c3, c4, c5)]}; R4 plan={plan4}",
                  file=sys.stderr)

    def test_a_same_period_adopted_resumes_and_predicts(self):
        """When same_period wins on A, submit_candidate uploads its checkpoint with calibration metadata,
        predict serves it cleanly, and the next round can resume from that checkpoint as parent."""
        if "A" not in TASKS:
            self.skipTest("A not in TASKS")
        import shutil
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            app_copy = tmp / "app"
            shutil.copytree(APP, app_copy)
            for p in app_copy.rglob("*"):
                if p.is_file():
                    p.chmod(0o644)
                elif p.is_dir():
                    p.chmod(0o755)
            cs_file = app_copy / "contest_submission.py"
            txt = cs_file.read_text(encoding="utf-8")
            txt = txt.replace("ADOPT_PROBABILITY = 0.90", "ADOPT_PROBABILITY = 0.0")
            txt = txt.replace('GUARD = {"classification": ("accuracy", 0.02)', 'GUARD = {"classification": ("accuracy", 1.0)')
            txt = txt.replace("better(task, metrics[name][primary], base[primary])", "True")
            txt = txt.replace("raw_cands = candidate_policies(", "raw_cands = [] if rnd.round_index == 2 else candidate_policies(")
            cs_file.write_text(txt, encoding="utf-8")

            (tmp / "previous").mkdir()
            (tmp / "previous" / "checkpoint.npz").write_bytes((DATA / "A" / "checkpoint.npz").read_bytes())
            train = [l for l in (DATA / "A" / "public" / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            val = [l for l in (DATA / "A" / "public" / "validation.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            half = len(val) // 2

            for round_index, tr_lines, va_lines in [
                (1, train, val),
                (2, train + val[:half], val[half:]),
                (3, train + val[:half + 20], val[half + 20:]),
            ]:
                (tmp / f"tr{round_index}.jsonl").write_text("\n".join(tr_lines) + "\n", encoding="utf-8")
                (tmp / f"va{round_index}.jsonl").write_text("\n".join(va_lines) + "\n", encoding="utf-8")
                frame = start_frame("A", tmp / "previous")
                frame["round_index"] = round_index
                proj = frame["task_contract"]["public_projection"]
                proj["train_path"], proj["validation_path"] = str(tmp / f"tr{round_index}.jsonl"), str(tmp / f"va{round_index}.jsonl")
                if round_index > 1:
                    frame["state_path"] = str(tmp / "work" / f"rsi-round-{round_index - 1:02d}" / "state")
                host = Host(frame, fake_model(True))
                with open(tmp / f"err{round_index}.txt", "w", encoding="utf-8") as err:
                    proc = subprocess.Popen([sys.executable, str(app_copy / "harness.py"), "train"], cwd=app_copy,
                                            env=dict(self.env(tmp), ARS_A_DRIFT_ADAPTER="0"),
                                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True)
                    th = host.serve(proc)
                    proc.wait(timeout=300)
                    th.join(timeout=30)
                stderr = (tmp / f"err{round_index}.txt").read_text(encoding="utf-8")
                self.assertIsNone(host.failure, stderr[-3000:])
                self.assertEqual(proc.returncode, 0, stderr[-3000:])
                if round_index == 2:
                    self.assertEqual(host.record["configuration"]["choice"], "same_period")
                    self.assertEqual(host.record["selected_artifact_id"], "model-test-1")
                    adopted_ckpt = tmp / "work" / "rsi-round-02" / "candidates" / "same_period" / "checkpoint.npz"
                    self.assertTrue(adopted_ckpt.is_file())
                    (tmp / "previous" / "checkpoint.npz").write_bytes(adopted_ckpt.read_bytes())
                    sample_rows = [json.loads(l) for l in va_lines[:3]]
                    payload = "".join(json.dumps({"task": "classification", "inputs": r["inputs"]}) + "\n" for r in sample_rows)
                    pred_env = self.env(tmp / "pred")
                    pred_env["CONTEST_ARTIFACT_PATH"] = str(adopted_ckpt)
                    out = subprocess.run([sys.executable, str(APP / "harness.py"), "predict"], cwd=APP,
                                         env=pred_env, input=payload, capture_output=True, text=True, timeout=60)
                    self.assertEqual(out.returncode, 0, out.stderr[-2000:])
                    self.assertEqual(len(out.stdout.strip().splitlines()), 3)
                if round_index == 3:
                    self.assertIn("continue", host.record["configuration"]["candidates"])
                    self.assertIn("same_period", host.record["configuration"]["candidates"])

    def test_a_drift_adapter_adopted_resumes_and_predicts(self):
        """Round 1 migrates to the dual-view drift adapter, Round 2 with no new data skips retraining,
        Round 3 with new data resumes the migrated checkpoint into multi-batch dual_hybrid, and predict
        serves the migrated checkpoint identically to Model.load."""
        if "A" not in TASKS:
            self.skipTest("A not in TASKS")
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            (tmp / "previous").mkdir()
            (tmp / "previous" / "checkpoint.npz").write_bytes((DATA / "A" / "checkpoint.npz").read_bytes())
            train = [l for l in (DATA / "A" / "public" / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            val = [l for l in (DATA / "A" / "public" / "validation.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            half = len(val) // 2

            for round_index, tr_lines, va_lines in [
                (1, train, val),
                (2, train, val),
                (3, train + val[:half], val[half:]),
            ]:
                (tmp / f"tr{round_index}.jsonl").write_text("\n".join(tr_lines) + "\n", encoding="utf-8")
                (tmp / f"va{round_index}.jsonl").write_text("\n".join(va_lines) + "\n", encoding="utf-8")
                frame = start_frame("A", tmp / "previous")
                frame["round_index"] = round_index
                proj = frame["task_contract"]["public_projection"]
                proj["train_path"], proj["validation_path"] = str(tmp / f"tr{round_index}.jsonl"), str(tmp / f"va{round_index}.jsonl")
                if round_index > 1:
                    frame["state_path"] = str(tmp / "work" / f"rsi-round-{round_index - 1:02d}" / "state")
                host = Host(frame, fake_model(True))
                with open(tmp / f"err{round_index}.txt", "w", encoding="utf-8") as err:
                    proc = subprocess.Popen([sys.executable, str(APP / "harness.py"), "train"], cwd=APP,
                                            env=self.env(tmp), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True)
                    th = host.serve(proc)
                    proc.wait(timeout=300)
                    th.join(timeout=30)
                stderr = (tmp / f"err{round_index}.txt").read_text(encoding="utf-8")
                self.assertIsNone(host.failure, stderr[-3000:])
                self.assertEqual(proc.returncode, 0, stderr[-3000:])
                cfg = host.record["configuration"]
                if round_index == 1:
                    self.assertIn(cfg["choice"], ("viewA_ridge_b50", "viewA_ridge_b75"))
                    self.assertEqual(host.record["selected_artifact_id"], "model-test-1")
                    adopted_ckpt = tmp / "work" / "rsi-round-01" / "candidates" / cfg["choice"] / "checkpoint.npz"
                    self.assertTrue(adopted_ckpt.is_file())
                    (tmp / "previous" / "checkpoint.npz").write_bytes(adopted_ckpt.read_bytes())
                    sample_rows = [json.loads(l) for l in va_lines[:5]]
                    payload = "".join(json.dumps({"task": "classification", "inputs": r["inputs"]}) + "\n" for r in sample_rows)
                    pred_env = self.env(tmp / "pred")
                    pred_env["CONTEST_ARTIFACT_PATH"] = str(adopted_ckpt)
                    out = subprocess.run([sys.executable, str(APP / "harness.py"), "predict"], cwd=APP,
                                         env=pred_env, input=payload, capture_output=True, text=True, timeout=60)
                    self.assertEqual(out.returncode, 0, out.stderr[-2000:])
                    self.assertEqual(len(out.stdout.strip().splitlines()), 5)
                if round_index == 2:
                    self.assertTrue(cfg["data"]["gas_drift_adapter"]["skipped_no_new_data"])
                    self.assertEqual(cfg["choice"], "parent")
                if round_index == 3:
                    self.assertEqual(cfg["data"]["gas_drift_adapter"]["regime"], "multi_batch")
                    self.assertIn("dual_hybrid_beq", cfg["candidates"])
                    self.assertIn("viewB_hybrid", cfg["candidates"])

    def test_model_veto_keeps_parent(self):
        record, _ = self.run_round(TASKS[0], agree=False)
        self.assertEqual(record["selected_artifact_id"], f"baseline-{TASKS[0]}")

    def test_predict(self):
        for key in TASKS:
            task = CONTRACT[key][0]
            rows = []
            with open(DATA / key / "public" / "validation.jsonl", encoding="utf-8") as stream:
                for line in stream:
                    rows.append(json.loads(line))
                    if len(rows) == 5:
                        break
            payload = "".join(json.dumps({"task": task, "inputs": r["inputs"]}) + "\n" for r in rows)
            with tempfile.TemporaryDirectory() as t:
                env = self.env(Path(t))
                env["CONTEST_ARTIFACT_PATH"] = str(DATA / key / "checkpoint.npz")
                out = subprocess.run([sys.executable, str(APP / "harness.py"), "predict"], cwd=APP, env=env, input=payload,
                                     capture_output=True, text=True, timeout=120)
            self.assertEqual(out.returncode, 0, out.stderr[-2000:])
            lines = [json.loads(l) for l in out.stdout.strip().splitlines()]
            self.assertEqual(len(lines), 5)
            sys.path.insert(0, str(APP / "rsi"))
            import numpy as np
            from baselines.data import flatten
            from baselines.model import Model
            model = Model.load(str(DATA / key / "checkpoint.npz"))
            for row, got in zip(rows, lines):
                names, values = flatten(row["inputs"])
                x = np.array([[dict(zip(names, values))[p] for p in model.meta["paths"]]])
                want = model.predict(x)
                if task == "classification":
                    labels = [o["label"] for o in got["outputs"]]
                    self.assertEqual(labels, model.meta["classes"])
                    best = max(got["outputs"], key=lambda o: o["score"])["label"]
                    self.assertEqual(best, model.meta["classes"][int(want[0].argmax())])
                else:
                    self.assertAlmostEqual(got["outputs"]["value"], float(want[0]), places=6)


class EntryPrecheckTest(unittest.TestCase):
    """/app/harness.py (SDK entry) and /app/rsi/harness/ (our package) share the name "harness". The platform's
    entry pre-check (2026-11-27) loaded the submission without /app at the front of sys.path, and v1.2 then
    imported the entry file as "harness" and failed. Both ways must resolve to the package."""

    def check(self, code):
        env = dict(os.environ, PYTHONPATH=str(SDK))
        out = subprocess.run([sys.executable, "-c", code], cwd=APP, env=env, capture_output=True, text=True, timeout=120)
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        self.assertIn(str(Path("rsi") / "harness" / "runner.py"), out.stdout)

    def test_app_not_on_path_beforehand(self):
        self.check("import contest_submission\nfrom harness import runner\nprint(runner.__file__)")

    def test_entry_file_already_imported_as_harness(self):
        self.check(f"import sys\nsys.path.insert(0, {str(APP)!r})\nimport harness as entry\n"
                   "import contest_submission\nfrom harness import runner\nprint(runner.__file__)")


class NewRowsDecisionTest(unittest.TestCase):
    """decide_on_new_rows: judged on the new validation rows, with a guard on the older rows."""

    def setUp(self):
        for path in (str(SDK), str(APP), str(APP / "rsi")):
            if path in sys.path:
                sys.path.remove(path)
            sys.path.insert(0, path)
        import contest_submission
        self.cs = contest_submission

    def test_better_on_new_rows_within_the_old_rows_guard(self):
        import numpy as np
        rng = np.random.default_rng(0)
        y = np.concatenate([rng.uniform(500, 1500, 200), rng.uniform(0, 300, 20)])
        new = np.r_[np.zeros(200, bool), np.ones(20, bool)]
        parent = y + np.r_[rng.normal(0, 300, 200), rng.normal(300, 50, 20)]       # badly off on the new rows
        good = y + np.r_[rng.normal(0, 315, 200), rng.normal(20, 50, 20)]          # learned them, old rows ~5 % worse
        forgot = y + np.r_[rng.normal(0, 450, 200), rng.normal(20, 50, 20)]        # learned them, old rows much worse
        choice, table = self.cs.decide_on_new_rows("regression", 0, y, {"parent": parent, "good": good,
                                                                       "forgot": forgot}, 3, new)
        self.assertEqual(choice, "good")
        self.assertTrue(table["good"]["passes"])
        self.assertFalse(table["forgot"]["guard_ok"])
        self.assertGreater(table["good"]["p_better_than_parent"], 0.9)
        choice, _ = self.cs.decide_on_new_rows("regression", 0, y, {"parent": parent, "forgot": forgot}, 3, new)
        self.assertEqual(choice, "parent")

    def test_per_stage_independent_guard_blocks_forgetting_even_when_base_improves(self):
        import numpy as np
        rng = np.random.default_rng(1)
        # 1600 base rows + 4 stage_r05 rows + 20 cur new rows
        y_base = rng.uniform(500, 1500, 1600)
        y_r05 = np.array([10.0, 20.0, 30.0, 40.0])
        y_new = rng.uniform(50, 250, 20)
        y = np.concatenate([y_base, y_r05, y_new])
        m_base = np.r_[np.ones(1600, bool), np.zeros(4, bool), np.zeros(20, bool)]
        m_r05 = np.r_[np.zeros(1600, bool), np.ones(4, bool), np.zeros(20, bool)]
        m_new = np.r_[np.zeros(1600, bool), np.zeros(4, bool), np.ones(20, bool)]

        parent = y + np.r_[rng.normal(0, 650, 1600), np.array([40.0, -40.0, 40.0, -40.0]), rng.normal(500, 30, 20)]
        # forgot_r05 IMPROVES the 1600 base rows (650 -> 600) AND crushes new rows, so pooled old-row RMSE improves,
        # YET it destroys the 4-row stage_r05 slice (RMSE 40 -> 250)! Independent stage guard MUST reject it!
        forgot_r05 = y + np.r_[rng.normal(0, 600, 1600), np.array([250.0, 250.0, 250.0, 250.0]), rng.normal(20, 10, 20)]
        good = y + np.r_[rng.normal(0, 610, 1600), np.array([42.0, -42.0, 42.0, -42.0]), rng.normal(25, 10, 20)]

        choice, table = self.cs.decide_on_new_rows(
            "regression", 0, y, {"parent": parent, "forgot_r05": forgot_r05, "good": good}, 8, m_new,
            stage_masks={"stage_r05": m_r05}, base_mask=m_base,
        )
        self.assertEqual(choice, "good")
        self.assertFalse(table["forgot_r05"]["guard_ok"])
        self.assertIn("stage_r05", table["forgot_r05"]["failed_guards"])
        self.assertTrue(table["good"]["guard_ok"])
        self.assertTrue(table["good"]["passes"])
        choice_only_forgot, _ = self.cs.decide_on_new_rows(
            "regression", 0, y, {"parent": parent, "forgot_r05": forgot_r05}, 8, m_new,
            stage_masks={"stage_r05": m_r05}, base_mask=m_base,
        )
        self.assertEqual(choice_only_forgot, "parent")

        # Even if static happens to score well on cur new rows, decide_on_new_rows must NEVER select "static"!
        lucky_static = y + np.r_[rng.normal(0, 600, 1600), np.array([250.0, 250.0, 250.0, 250.0]), rng.normal(5, 5, 20)]
        choice_with_static, tbl_s = self.cs.decide_on_new_rows(
            "regression", 0, y, {"parent": parent, "static": lucky_static}, 8, m_new,
            stage_masks={"stage_r05": m_r05}, base_mask=m_base,
        )
        self.assertEqual(choice_with_static, "parent")
        self.assertFalse(tbl_s["static"]["passes"])


class HelperTest(unittest.TestCase):
    """The new-data and class-weighting helpers, imported from the app directory."""

    def setUp(self):
        for path in (str(SDK), str(APP), str(APP / "rsi")):     # rsi/ first: /app/harness.py must not shadow rsi/harness
            if path in sys.path:
                sys.path.remove(path)
            sys.path.insert(0, path)
        import contest_submission
        self.cs = contest_submission

    def test_class_weighted_policy_passes_the_policy_checks(self):
        from harness.constraints import check_policy_source
        for name in ("policy_pick.py",):
            source = self.cs.class_weighted((APP / "rsi" / "policies" / name).read_text(encoding="utf-8"))
            self.assertIn("np.bincount", source)
            self.assertEqual(check_policy_source(source), [])
        with self.assertRaises(ValueError):
            self.cs.class_weighted("def sample_weights(y, task, num_classes):\n    return y\n")

    def test_seen_ids_and_recent_file(self):
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            self.assertEqual(self.cs.load_seen(tmp), set())
            rows = [{"id": f"r{i}", "inputs": {"x": i}, "answer": "a"} for i in range(5)]
            (tmp / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            self.cs.save_seen(tmp, {self.cs.row_key(f"r{i}") for i in range(3)})
            seen = self.cs.load_seen(tmp)
            new = {self.cs.row_key(r["id"]) for r in rows} - seen
            path = self.cs.write_recent(tmp / "train.jsonl", new, tmp / "recent.jsonl", copies=2)
            ids = [json.loads(l)["id"] for l in Path(path).read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(ids), 5 + 2 * 2)
            self.assertEqual(len(ids), len(set(ids)))                     # copies get unique ids
            self.assertEqual(sorted(i for i in ids if "#" in i), ["r3#recent1", "r3#recent2", "r4#recent1", "r4#recent2"])
            old = self.cs.MAX_TRAIN_BYTES
            try:
                self.cs.MAX_TRAIN_BYTES = 10                              # too large -> no file, no candidate
                self.assertIsNone(self.cs.write_recent(tmp / "train.jsonl", new, tmp / "recent2.jsonl"))
                self.assertFalse((tmp / "recent2.jsonl").exists())
            finally:
                self.cs.MAX_TRAIN_BYTES = old

    def test_same_period_calibration_actions_and_determinism(self):
        import numpy as np
        from baselines.model import Model
        from harness.dataio import load_dataset

        parent_ckpt = DATA / "A" / "checkpoint.npz"
        parent = Model.load(str(parent_ckpt))
        tr = load_dataset(str(DATA / "A" / "public" / "train.jsonl"),
                          parent.meta["task"], parent.meta["classes"], parent.meta["paths"])
        n = len(tr["y"])
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            # Case 1: <= 2 classes and <= 10% rows -> history_mix
            cls0 = np.flatnonzero(tr["y"] == 0)[:5]
            mask_mix = np.zeros(n, dtype=bool)
            mask_mix[cls0] = True
            ckpt1, info1 = self.cs.train_same_period_calibration(parent_ckpt, tr, mask_mix, 3, tmp / "mix1")
            ckpt1b, _ = self.cs.train_same_period_calibration(parent_ckpt, tr, mask_mix, 3, tmp / "mix2")
            self.assertEqual(info1["action"], "history_mix")
            self.assertEqual(info1["released_classes"], 1)
            self.assertEqual(info1["updates"], 20)
            m1 = Model.load(str(ckpt1))
            m1b = Model.load(str(ckpt1b))
            self.assertEqual(m1.meta["steps"], parent.meta["steps"] + 20)
            for name in ("w1", "b1", "w2", "b2"):
                self.assertTrue(np.array_equal(m1.params[name], m1b.params[name]))

            # Case 2: > 2 classes / > 10% rows -> recent_only
            mask_recent = np.zeros(n, dtype=bool)
            mask_recent[n // 2:] = True
            ckpt2, info2 = self.cs.train_same_period_calibration(parent_ckpt, tr, mask_recent, 4, tmp / "recent")
            self.assertEqual(info2["action"], "recent_only")
            self.assertGreater(info2["released_classes"], 2)
            m2 = Model.load(str(ckpt2))
            self.assertEqual(m2.meta["steps"], parent.meta["steps"] + 20)
            self.assertTrue(np.all(np.isfinite(m2.predict(tr["x"][:5]))))


    def test_b_clean_base_and_three_bucket_stage_writer(self):
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            # 100 base rows (answers 10..1000) + 4 prev_stage rows (answers 20..50) + 5 cur_stage rows (answers 1500!)
            rows = (
                [{"id": f"b{i}", "inputs": {"x": i}, "answer": float((i + 1) * 10)} for i in range(100)]
                + [{"id": f"p{i}", "inputs": {"x": i}, "answer": float(20 + i * 10)} for i in range(4)]
                + [{"id": f"c{i}", "inputs": {"x": i}, "answer": float(100 + i * 20)} for i in range(5)]
            )
            tr_file = tmp / "tr.jsonl"
            tr_file.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            base_keys = {self.cs.row_key(f"b{i}") for i in range(100)}
            prev_keys = [self.cs.row_key(f"p{i}") for i in range(4)]
            cur_keys = {self.cs.row_key(f"c{i}") for i in range(5)}

            # Clean base with cutoff=700 keeps 70 rows (>= 64)
            clean_p, kept = self.cs.write_b_clean_base(tr_file, base_keys, 700.0, tmp / "clean.jsonl")
            self.assertIsNotNone(clean_p)
            self.assertEqual(kept, 70)

            # 3-bucket writer: base filtered to 70, prev stage replayed, cur stage x10, all IDs unique
            out_p, info = self.cs.write_b_stage_train(
                tr_file, base_keys, 700.0, [{"round": 5, "keys": prev_keys, "max_y": 50.0}],
                cur_keys, 10, tmp / "stage.jsonl",
            )
            self.assertIsNotNone(out_p)
            self.assertEqual(info["base_clean_rows"], 70)
            self.assertGreaterEqual(info["prev_stage_mults"]["r05"], 2)
            self.assertEqual(info["cur_mult"], 10)
            written_ids = [json.loads(l)["id"] for l in Path(out_p).read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(written_ids), len(set(written_ids)))
            # Adaptive cutoff raised to 1000 keeps all 100 base rows
            out_p2, info2 = self.cs.write_b_stage_train(
                tr_file, base_keys, 1000.0, [{"round": 5, "keys": prev_keys, "max_y": 50.0}],
                cur_keys, 10, tmp / "stage2.jsonl",
            )
            self.assertEqual(info2["base_clean_rows"], 100)

    def test_clip_utf8_respects_sdk_byte_limit(self):
        heavy = "中文理由测试" * 400
        clipped = self.cs.clip_utf8(heavy, 3900)
        self.assertLessEqual(len(clipped.encode("utf-8")), 3900)
        self.assertGreater(len(clipped.encode("utf-8")), 3890)


if __name__ == "__main__":
    unittest.main(verbosity=2)
