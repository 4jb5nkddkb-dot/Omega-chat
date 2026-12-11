#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""OpenAI 兼容云端假服务测试：标准库 http.server 在 localhost 随机端口
起一个写死的 OpenAI 兼容服务，验证探测、连接、选模型、问答、考场记分
全链路。不用真 Key、不用真联网。假服务只认两条路：
GET /models（两个模型），POST /chat/completions（写死的回复，末尾带
一个《移动》工具调用）。MODE 可以切 "unauthorized"（401）、
"empty"（回空话）、"slow"（慢回）、"emptylist"（模型列表为空）、
"nomodels"（没有 /models 接口，404）、"badmodel"（模型名不存在，
chat 回 404）、"reasoning"（只有 reasoning_content、正文空）、
"reasoning_ok"（思考 + 正文都有）、"ratelimit"（前两次 POST 回
429，之后正常）、"ratelimit_always"（一直 429）几档，
验失败的人话和手填兜底。

运行：QT_QPA_PLATFORM=offscreen ~/workspace/qt-venv/bin/python \
         tests/openai_fake_server_test.py
全部断言通过则打印 ALL OPENAI FAKE SERVER TESTS PASSED。
测试里只用 "test-key" 这类假值；真 Key 绝不出现在这里。
"""
import json
import os
import stat
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

_HERE = Path(__file__).resolve().parent
ROOT = _HERE.parent if _HERE.name in ("tests", "tools", "legacy") else _HERE
GUI = ROOT / "omega_v010" / "gui"
sys.path.insert(0, str(GUI))

import openai_compat_provider as ocp

REQUESTS = []  # 假服务收到的请求，供断言用
CANNED_REPLY = "你在花果山。《移动》水帘洞】"


class FakeOpenAI(BaseHTTPRequestHandler):
    # ok | unauthorized | empty | slow | emptylist | nomodels | badmodel
    # | reasoning | reasoning_ok | ratelimit | ratelimit_always
    mode = "ok"
    rate_limit_hits = 0  # ratelimit 档已回过几次 429

    def log_message(self, *a):  # 测试输出里不刷访问日志
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _check_auth(self):
        if FakeOpenAI.mode == "unauthorized":
            return False
        return self.headers.get("Authorization") == "Bearer test-key"

    def do_GET(self):
        if self.path != "/models":
            self._json({"error": "not found"}, code=404)
            return
        if FakeOpenAI.mode == "nomodels":
            # 服务没有 /models 接口：不管 Key 对不对都 404。
            self._json({"error": "not found"}, code=404)
            return
        if FakeOpenAI.mode == "slow":
            time.sleep(1.5)
        if not self._check_auth():
            self._json({"error": {"message": "Incorrect API key",
                                  "type": "invalid_request_error",
                                  "code": "invalid_api_key"}}, code=401)
            return
        REQUESTS.append(("GET", "/models", None))
        if FakeOpenAI.mode == "emptylist":
            self._json({"object": "list", "data": []})
            return
        self._json({"object": "list", "data": [
            {"id": "gpt-4o-mini", "object": "model"},
            {"id": "gpt-4o", "object": "model"}]})

    def do_POST(self):
        if self.path != "/chat/completions":
            self._json({"error": "not found"}, code=404)
            return
        if FakeOpenAI.mode == "slow":
            time.sleep(1.5)
        if not self._check_auth():
            self._json({"error": {"message": "Incorrect API key",
                                  "type": "invalid_request_error",
                                  "code": "invalid_api_key"}}, code=401)
            return
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n).decode("utf-8"))
        REQUESTS.append(("POST", "/chat/completions", body))
        if FakeOpenAI.mode == "ratelimit_always" or (
                FakeOpenAI.mode == "ratelimit"
                and FakeOpenAI.rate_limit_hits < 2):
            # 限流：回 429（ratelimit 档只回前两次，之后放行）。
            FakeOpenAI.rate_limit_hits += 1
            self._json({"error": {"message": "rate limited",
                                  "type": "rate_limit_error",
                                  "code": "rate_limit_exceeded"}},
                       code=429)
            return
        if FakeOpenAI.mode == "badmodel":
            # 模型名在这个地址上不存在：chat 回 404。
            self._json({"error": {"message": "model not found",
                                  "type": "invalid_request_error",
                                  "code": "model_not_found"}}, code=404)
            return
        if FakeOpenAI.mode == "empty":
            content = "   "
        else:
            content = CANNED_REPLY
        message = {"role": "assistant", "content": content}
        if FakeOpenAI.mode in ("reasoning", "reasoning_ok"):
            # 推理型模型：思考在 reasoning_content 里。
            message["reasoning_content"] = "先想一想，状态里说在取经路……"
            if FakeOpenAI.mode == "reasoning":
                # 思考把额度用完了，正文是空的。
                message["content"] = ""
        self._json({"id": "chatcmpl-test", "object": "chat.completion",
                    "choices": [{"index": 0,
                                 "message": message,
                                 "finish_reason": "stop"}]})


class QuietServer(ThreadingHTTPServer):
    """超时测试里客户端先断了，写回时断管是预期的，不刷 traceback。"""

    def handle_error(self, request, client_address):
        exc = sys.exc_info()[1]
        if isinstance(exc, (BrokenPipeError, ConnectionResetError)):
            return
        super().handle_error(request, client_address)


def _pump_until(app, cond, timeout=10.0, step=0.05):
    deadline = time.time() + timeout
    while time.time() < deadline:
        app.processEvents()
        if cond():
            return True
        time.sleep(step)
    app.processEvents()
    return cond()


def main():
    server = QuietServer(("127.0.0.1", 0), FakeOpenAI)
    port = server.server_address[1]
    base = f"http://127.0.0.1:{port}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        # ---- 提供方层：探测、生成、失败 ----
        models = ocp.probe(base, "test-key")
        assert models == [{"name": "gpt-4o"}, {"name": "gpt-4o-mini"}], models
        assert ocp.probe("http://127.0.0.1:9", "test-key") is None, \
            "死端口该返回 None"
        m, reason = ocp.probe_reason(base, "test-key")
        assert reason is None and m is not None, (m, reason)
        FakeOpenAI.mode = "unauthorized"
        m, reason = ocp.probe_reason(base, "bad-key")
        assert m is None and reason == "unauthorized", (m, reason)
        assert ocp.probe(base, "bad-key") is None, "错 Key 该返回 None"
        FakeOpenAI.mode = "ok"
        prov = ocp.OpenAICompatProvider("gpt-4o-mini", base_url=base,
                                        api_key="test-key")
        assert prov.kind == "openai"
        assert prov.display_name == "云端 · gpt-4o-mini"
        reply = prov.generate("世界状态。你在取经路。\n你在什么地方。", 32)
        assert reply == CANNED_REPLY, reply
        chat = [b for m, p, b in REQUESTS if m == "POST"][0]
        assert chat["model"] == "gpt-4o-mini"
        assert chat["temperature"] == 0.0
        assert chat["max_tokens"] >= 2048, \
            "推理型模型要思考额度，max_tokens 下限不能太小"
        assert "《移动》花果山】" in chat["messages"][0]["content"], \
            "system 里要带工具格式教学"
        assert chat["messages"][0]["role"] == "system"
        assert "世界状态。" in chat["messages"][1]["content"]
        assert chat["messages"][1]["role"] == "user"
        # 错 Key：401 要说 Key 不对。
        bad = ocp.OpenAICompatProvider("gpt-4o-mini", base_url=base,
                                       api_key="bad-key")
        try:
            bad.generate("hi", 16)
            raise AssertionError("错 Key 该抛错")
        except RuntimeError as e:
            assert "Key 不对" in str(e) and "401" in str(e), e
        # 空回复：要说回了空话。
        FakeOpenAI.mode = "empty"
        try:
            prov.generate("hi", 16)
            raise AssertionError("空回复该抛错")
        except RuntimeError as e:
            assert "空话" in str(e), e
        FakeOpenAI.mode = "ok"
        # 推理型模型只有思考、正文空：要说只想了没说话，不说回空话。
        FakeOpenAI.mode = "reasoning"
        try:
            prov.generate("hi", 16)
            raise AssertionError("只有思考该抛错")
        except RuntimeError as e:
            assert "只想了没说话" in str(e), e
        # 思考 + 正文都有：只取正文，思考不进答案。
        FakeOpenAI.mode = "reasoning_ok"
        assert prov.generate("hi", 16) == CANNED_REPLY
        FakeOpenAI.mode = "ok"
        # 限流：前两次 429、等一会重试后成功（等待改成极小值，不真等）。
        real_delays = ocp.RETRY_DELAYS
        ocp.RETRY_DELAYS = (0.01, 0.01, 0.01, 0.01)
        try:
            FakeOpenAI.mode = "ratelimit"
            FakeOpenAI.rate_limit_hits = 0
            assert prov.generate("hi", 16) == CANNED_REPLY
            assert FakeOpenAI.rate_limit_hits == 2
            # 一直限流：重试用完要说限流了。
            FakeOpenAI.mode = "ratelimit_always"
            try:
                prov.generate("hi", 16)
                raise AssertionError("一直限流该抛错")
            except RuntimeError as e:
                assert "限流" in str(e) and "429" in str(e), e
        finally:
            ocp.RETRY_DELAYS = real_delays
            FakeOpenAI.mode = "ok"
        # 模型名不存在（chat 回 404）：要指明是模型名的问题，
        # 指向回第一页核对/自动识别，不许说服务断了。
        FakeOpenAI.mode = "badmodel"
        try:
            prov.generate("hi", 16)
            raise AssertionError("模型名不存在该抛错")
        except RuntimeError as e:
            assert "没有「gpt-4o-mini」这个模型名" in str(e), e
            assert "404" in str(e) and "自动识别" in str(e), e
            assert "服务断了" not in str(e), e
        FakeOpenAI.mode = "ok"
        # 死服务：要说连不上。
        dead = ocp.OpenAICompatProvider("gpt-4o-mini",
                                        base_url="http://127.0.0.1:9",
                                        api_key="test-key")
        try:
            dead.generate("hi", 16)
            raise AssertionError("死服务该抛错")
        except RuntimeError as e:
            assert "连不上" in str(e), e
        # 超时：慢服务 + 短超时，要说超时了。
        FakeOpenAI.mode = "slow"
        slow = ocp.OpenAICompatProvider("gpt-4o-mini", base_url=base,
                                        api_key="test-key", timeout=0.3)
        try:
            slow.generate("hi", 16)
            raise AssertionError("慢服务该超时")
        except RuntimeError as e:
            assert "超时" in str(e), e
        assert ocp.probe_reason(base, "test-key", timeout=0.2)[1] == "timeout"
        FakeOpenAI.mode = "ok"

        # ---- 界面层：填三行、点连接、出卡、点卡进第二页、问一句 ----
        import omega_qt_gui as qt
        from PySide6.QtWidgets import QApplication, QLineEdit
        app = QApplication(sys.argv)
        app.setStyle("Fusion")
        app.setStyleSheet(qt.INK_QSS)
        with tempfile.TemporaryDirectory() as d:
            win = qt.MainWindow(ckpt=None, data_dir=d)
            win.show()
            # 三行都空着，点连接先拦 Key（模型名可留空，连接后自动
            # 识别）；只填模型名再点，还是拦 Key。
            assert win.openai_base_edit.placeholderText().endswith("/v1")
            assert win.openai_key_edit.echoMode() == QLineEdit.EchoMode.Password
            win.openai_connect_btn.click()
            app.processEvents()
            assert "先填 Key" in win.openai_status_label.text(), \
                win.openai_status_label.text()
            win.openai_model_edit.setText("gpt-4o-mini")
            win.openai_connect_btn.click()
            app.processEvents()
            assert "Key" in win.openai_status_label.text()
            # 填好三行点连接：卡出来，配置和 Key 分两个文件存好。
            win.openai_base_edit.setText(base)
            win.openai_key_edit.setText("test-key")
            win.openai_connect_btn.click()
            ok = _pump_until(
                app, lambda: "gpt-4o-mini" in win.openai_cards, timeout=10.0)
            assert ok, win.openai_status_label.text()
            assert "已连上" in win.openai_status_label.text()
            assert win.openai_key_edit.text() == "", "连上后 Key 框要清空"
            cfg = json.loads((Path(d) / "openai_config.json").read_text(
                encoding="utf-8"))
            assert cfg == {"base_url": base, "model": "gpt-4o-mini"}, cfg
            key_path = Path(d) / "openai_key.txt"
            assert key_path.read_text(encoding="utf-8").strip() == "test-key"
            assert stat.S_IMODE(key_path.stat().st_mode) == 0o600
            # 点卡进第二页：记住的是 provider openai，Key 没进 last_model。
            win.openai_cards["gpt-4o-mini"].click()
            app.processEvents()
            assert win.game is not None, "云端模型没加载"
            assert win.game.provider is not None
            assert win.game.provider.kind == "openai"
            assert win.stack.currentWidget() is win.page_kinds
            assert "云端 · gpt-4o-mini" in win.kinds_model_label.text()
            saved = json.loads((Path(d) / "last_model.json").read_text(
                encoding="utf-8"))
            assert saved == {"provider": "openai",
                             "model": "gpt-4o-mini"}, saved
            assert "test-key" not in (Path(d) / "last_model.json").read_text(
                encoding="utf-8")
            # 问一句：工具调用真动了世界。
            win.kind_buttons["ask"].click()
            app.processEvents()
            assert win.game.state.visitor_location == "取经路"
            win.ask_buttons[0].click()
            ok = _pump_until(app, lambda: not win.busy, timeout=10.0)
            assert ok, "云端问答没回来"
            assert CANNED_REPLY in win.log.toPlainText(), win.log.toPlainText()
            assert win.game.state.visitor_location == "水帘洞", \
                win.game.state.visitor_location
            assert "世界动了" in win.log.toPlainText(), win.log.toPlainText()
            # 考场：云端模型跑完整张卷子，成绩记 provider openai，
            # 成绩文件里没有 Key。
            win.kind_buttons["exam"].click()
            app.processEvents()
            win.exam_model_btn.click()
            ok = _pump_until(app, lambda: not win._exam_busy, timeout=30.0)
            assert ok, "云端模型考卷子没跑完"
            assert "总分" in win.exam_result.text() or \
                "/24" in win.exam_result.text(), win.exam_result.text()
            import benchmark as bm
            results_path = Path(d) / bm.RESULTS_FILE
            runs = bm.load_results(results_path)["runs"]
            exam_runs = [r for r in runs if r.get("kind") == "exam"]
            assert len(exam_runs) == 1, runs
            assert exam_runs[0]["provider"] == "openai", exam_runs[0]
            assert "test-key" not in results_path.read_text(encoding="utf-8")
            win.close()
        # ---- 界面层：错 Key 点连接，只写一句人话，不弹窗、不出卡 ----
        with tempfile.TemporaryDirectory() as d:
            win = qt.MainWindow(ckpt=None, data_dir=d)
            win.show()
            FakeOpenAI.mode = "unauthorized"
            win.openai_base_edit.setText(base)
            win.openai_key_edit.setText("bad-key")
            win.openai_model_edit.setText("gpt-4o-mini")
            win.openai_connect_btn.click()
            ok = _pump_until(
                app, lambda: "Key 不对" in win.openai_status_label.text(),
                timeout=10.0)
            assert ok, win.openai_status_label.text()
            assert not win.openai_cards, "错 Key 不该出卡"
            assert not (Path(d) / "openai_key.txt").exists(), \
                "错 Key 不该存 Key 文件"
            win.close()
            FakeOpenAI.mode = "ok"
        # ---- 界面层：只填地址 + Key，自动列出模型，下拉点选出卡 ----
        with tempfile.TemporaryDirectory() as d:
            win = qt.MainWindow(ckpt=None, data_dir=d)
            win.show()
            assert not win.openai_model_combo.isVisible(), \
                "没连接之前下拉该藏着"
            win.openai_base_edit.setText(base)
            win.openai_key_edit.setText("test-key")
            # 模型名留空点连接：该列出假服务的两个模型。
            win.openai_connect_btn.click()
            ok = _pump_until(
                app, lambda: win.openai_model_combo.isVisible(),
                timeout=10.0)
            assert ok, win.openai_status_label.text()
            names = [win.openai_model_combo.itemText(i)
                     for i in range(win.openai_model_combo.count())]
            assert names == ["gpt-4o", "gpt-4o-mini"], names
            assert "共 2 个模型" in win.openai_status_label.text()
            assert not win.openai_cards, "还没选模型，不该出卡"
            assert win.openai_key_edit.text() == "", "连上后 Key 框要清空"
            assert (Path(d) / "openai_key.txt").read_text(
                encoding="utf-8").strip() == "test-key"
            # 在下拉里选 gpt-4o-mini：模型名框填好、配置存好、卡出来。
            idx = names.index("gpt-4o-mini")
            win.openai_model_combo.setCurrentIndex(idx)
            win.openai_model_combo.activated.emit(idx)
            app.processEvents()
            assert win.openai_model_edit.text() == "gpt-4o-mini"
            assert "gpt-4o-mini" in win.openai_cards
            cfg = json.loads((Path(d) / "openai_config.json").read_text(
                encoding="utf-8"))
            assert cfg == {"base_url": base, "model": "gpt-4o-mini"}, cfg
            # 点卡选中：记住 provider openai，Key 没进 last_model。
            win.openai_cards["gpt-4o-mini"].click()
            app.processEvents()
            assert win.game is not None and win.game.provider is not None
            assert win.game.provider.kind == "openai"
            saved = json.loads((Path(d) / "last_model.json").read_text(
                encoding="utf-8"))
            assert saved == {"provider": "openai",
                             "model": "gpt-4o-mini"}, saved
            assert "test-key" not in (Path(d) / "last_model.json").read_text(
                encoding="utf-8")
            win.close()
        # ---- 界面层：列表为空，提示手填；手填后直连出卡 ----
        with tempfile.TemporaryDirectory() as d:
            win = qt.MainWindow(ckpt=None, data_dir=d)
            win.show()
            FakeOpenAI.mode = "emptylist"
            win.openai_base_edit.setText(base)
            win.openai_key_edit.setText("test-key")
            win.openai_connect_btn.click()
            ok = _pump_until(
                app, lambda: "手填模型名" in win.openai_status_label.text(),
                timeout=10.0)
            assert ok, win.openai_status_label.text()
            assert not win.openai_model_combo.isVisible()
            assert not win.openai_cards, "列表为空不该出卡"
            # Key 验过了（列表空也算）：已存本机、输入框清空。
            assert win.openai_key_edit.text() == ""
            assert (Path(d) / "openai_key.txt").exists()
            # 手填模型名再点连接：直接用填的，出卡（Key 用存好的）。
            win.openai_model_edit.setText("gpt-4o-mini")
            win.openai_connect_btn.click()
            ok = _pump_until(
                app, lambda: "gpt-4o-mini" in win.openai_cards,
                timeout=10.0)
            assert ok, win.openai_status_label.text()
            win.close()
            FakeOpenAI.mode = "ok"
        # ---- 界面层：服务没有 /models 接口，手填模型名兜底 ----
        with tempfile.TemporaryDirectory() as d:
            win = qt.MainWindow(ckpt=None, data_dir=d)
            win.show()
            FakeOpenAI.mode = "nomodels"
            win.openai_base_edit.setText(base)
            win.openai_key_edit.setText("test-key")
            win.openai_connect_btn.click()
            ok = _pump_until(
                app, lambda: "手填模型名" in win.openai_status_label.text(),
                timeout=10.0)
            assert ok, win.openai_status_label.text()
            assert not win.openai_cards
            assert not (Path(d) / "openai_key.txt").exists(), \
                "Key 没验过，不该存"
            assert win.openai_key_edit.text() == "test-key", \
                "Key 留在输入框里，填完模型名再点连接还用得上"
            win.openai_model_edit.setText("gpt-4o-mini")
            win.openai_connect_btn.click()
            ok = _pump_until(
                app, lambda: "gpt-4o-mini" in win.openai_cards,
                timeout=10.0)
            assert ok, win.openai_status_label.text()
            assert "没返回模型列表" in win.openai_status_label.text()
            assert (Path(d) / "openai_key.txt").exists()
            win.close()
            FakeOpenAI.mode = "ok"
    finally:
        server.shutdown()
        server.server_close()
    print("ALL OPENAI FAKE SERVER TESTS PASSED")


if __name__ == "__main__":
    main()
