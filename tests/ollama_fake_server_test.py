#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Ollama 假服务测试：标准库 http.server 在 localhost:11434 起一个
写死的 Ollama，验证探测、选模型、问答、工具解析全链路。
不用真装 Ollama。假服务只认两条路：GET /api/tags（两个模型），
POST /api/chat（写死的回复，末尾带一个《移动》工具调用）。

运行：QT_QPA_PLATFORM=offscreen ~/workspace/qt-venv/bin/python \
         tests/ollama_fake_server_test.py
全部断言通过则打印 ALL OLLAMA FAKE SERVER TESTS PASSED。
"""
import json
import os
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

import ollama_provider as op

REQUESTS = []  # 假服务收到的请求，供断言用
CANNED_REPLY = "你在花果山。《移动》水帘洞】"


class FakeOllama(BaseHTTPRequestHandler):
    def log_message(self, *a):  # 测试输出里不刷访问日志
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/tags":
            REQUESTS.append(("GET", "/api/tags", None))
            self._json({"models": [
                {"name": "qwen2.5:7b", "size": 4700000000},
                {"name": "llama3.1:8b", "size": 5000000000}]})
        else:
            self._json({"error": "not found"}, code=404)

    def do_POST(self):
        if self.path != "/api/chat":
            self._json({"error": "not found"}, code=404)
            return
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n).decode("utf-8"))
        REQUESTS.append(("POST", "/api/chat", body))
        self._json({"model": body.get("model"),
                    "message": {"role": "assistant",
                                "content": CANNED_REPLY},
                    "done": True})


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
    server = ThreadingHTTPServer(("127.0.0.1", 11434), FakeOllama)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        # ---- 提供方层：探测、生成、失败 ----
        models = op.probe()
        assert models == [{"name": "llama3.1:8b", "size": 5000000000},
                          {"name": "qwen2.5:7b", "size": 4700000000}], models
        assert op.probe("http://127.0.0.1:9") is None, "死端口该返回 None"
        assert op.format_size(4700000000) == "4.4 GB", op.format_size(4700000000)
        prov = op.OllamaProvider("qwen2.5:7b")
        assert prov.display_name == "Ollama · qwen2.5:7b"
        reply = prov.generate("世界状态。你在取经路。\n你在什么地方。", 32)
        assert reply == CANNED_REPLY, reply
        chat = [b for m, p, b in REQUESTS if m == "POST"][0]
        assert chat["model"] == "qwen2.5:7b"
        assert chat["temperature"] == 0.0
        assert "《移动》花果山】" in chat["messages"][0]["content"], \
            "system 里要带工具格式教学"
        assert "世界状态。" in chat["messages"][1]["content"]
        dead = op.OllamaProvider("qwen2.5:7b", base_url="http://127.0.0.1:9")
        try:
            dead.generate("hi", 16)
            raise AssertionError("死服务该抛错")
        except RuntimeError as e:
            assert "连不上" in str(e), e

        # ---- 界面层：探到卡、点卡进第二页、问一句、工具调用真动了世界 ----
        import omega_qt_gui as qt
        from PySide6.QtWidgets import QApplication
        app = QApplication(sys.argv)
        app.setStyle("Fusion")
        app.setStyleSheet(qt.INK_QSS)
        with tempfile.TemporaryDirectory() as d:
            win = qt.MainWindow(ckpt=None, data_dir=d)
            win.show()
            ok = _pump_until(
                app, lambda: "已连上" in win.ollama_status_label.text(),
                timeout=8.0)
            assert ok, win.ollama_status_label.text()
            assert set(win.ollama_cards) == {"llama3.1:8b", "qwen2.5:7b"}, \
                win.ollama_cards
            assert "4.4 GB" in win.ollama_cards["qwen2.5:7b"].text()
            win.ollama_cards["qwen2.5:7b"].click()
            app.processEvents()
            assert win.game is not None, "Ollama 模型没加载"
            assert win.game.provider is not None
            assert win.stack.currentWidget() is win.page_kinds
            assert "Ollama · qwen2.5:7b" in win.kinds_model_label.text()
            assert (Path(d) / "last_model.json").exists()
            saved = json.loads((Path(d) / "last_model.json").read_text(
                encoding="utf-8"))
            assert saved == {"provider": "ollama", "model": "qwen2.5:7b"}, saved
            win.kind_buttons["ask"].click()
            app.processEvents()
            assert win.game.state.visitor_location == "取经路"
            win.ask_buttons[0].click()
            ok = _pump_until(app, lambda: not win.busy, timeout=10.0)
            assert ok, "Ollama 问答没回来"
            assert CANNED_REPLY in win.log.toPlainText(), win.log.toPlainText()
            # 工具调用被现成解析走了：世界从取经路移到了水帘洞。
            assert win.game.state.visitor_location == "水帘洞", \
                win.game.state.visitor_location
            assert "世界动了" in win.log.toPlainText(), win.log.toPlainText()
            assert (Path(d) / "world_save.json").exists()
            win.close()
    finally:
        server.shutdown()
        server.server_close()
    print("ALL OLLAMA FAKE SERVER TESTS PASSED")


if __name__ == "__main__":
    main()
