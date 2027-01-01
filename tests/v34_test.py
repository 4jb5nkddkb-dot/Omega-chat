#!/usr/bin/env python3
# v34: Cosmos3-Nano 云端 text2video 进正式版，来源专业标注不混名。
import base64, json, sys, tempfile
from pathlib import Path
from unittest import mock
ROOT = Path(__file__).resolve().parents[1]; GUI = ROOT/"omega_v010"/"gui"
sys.path.insert(0, str(GUI))
import cosmos_video as cv
src = (GUI/"omega_qt_gui.py").read_text(encoding="utf-8")
assert 'VERSION = "v34"' in src and "cosmos_video" in src
assert "云端模型生成 · NVIDIA Cosmos3-Nano" in src
assert "本地模板渲染 · 无模型" in src
assert "不会偷偷改成本地渲染" in src and "与底部显示的问答模型无关" in src
spec = (ROOT/"omega_v010"/"packaging"/"omega_world.spec").read_text(encoding="utf-8")
assert '"cosmos_video"' in spec
req = cv.build_request(" 孙悟空练功 ")
assert req == {"model_mode":"text2video","prompt":"孙悟空练功",
               "resolution":"480_16_9","num_frames":121,"fps":24}
try: cv.build_request("  "); assert False
except cv.CosmosVideoError: pass
# 模拟接口返回：请求形状/鉴权头/b64 解码全走真代码
captured = {}
class Resp:
    def __enter__(self): return self
    def __exit__(self,*a): pass
    def read(self): return json.dumps(
        {"b64_video": base64.b64encode(b"FAKEMP4").decode()}).encode()
def fake_urlopen(req, timeout=None):
    captured["url"]=req.full_url; captured["body"]=json.loads(req.data)
    captured["auth"]=req.headers.get("Authorization"); return Resp()
with tempfile.TemporaryDirectory() as d, \
     mock.patch.object(cv.urllib.request,"urlopen",fake_urlopen), \
     mock.patch.object(cv,"ensure_playable",
                       lambda p:(p,{"codec":"h264","width":854,"height":480,"duration":5.0})):
    path, info = cv.generate("孙悟空练功","test-key",Path(d)/"cosmos_1.mp4")
    assert path.read_bytes()==b"FAKEMP4" and info["codec"]=="h264"
assert captured["url"].endswith("/cosmos/nvidia/cosmos3-nano")
assert captured["body"]["model_mode"]=="text2video" and captured["body"]["num_frames"]==121
assert captured["auth"]=="Bearer test-key"
try: cv.generate("x","",Path("/tmp/nope.mp4")); assert False
except cv.CosmosVideoError as e: assert "Key" in str(e)
print("v34 cosmos video test OK")
