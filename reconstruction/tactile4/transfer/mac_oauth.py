"""Mac-only desktop OAuth. Use the existing audited system-Python relay for each lane."""

import fcntl
import json
import logging
import os
import resource
import signal
import subprocess
import threading
import time
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from google.auth.exceptions import RefreshError, TransportError
from google.auth.transport.requests import Request
from google_auth_oauthlib.flow import InstalledAppFlow

SCOPE = "https://www.googleapis.com/auth/drive.readonly"
TOKEN = "https://oauth2.googleapis.com/token"
AUTH = "https://accounts.google.com/o/oauth2/auth"
LANES = ("video", "sample", "afs", "loose")
STOP = threading.Event()


class InvalidGrant(Exception):
    pass


def desktop_config(path):
    if (
        path.is_symlink()
        or not path.is_file()
        or path.stat().st_uid != os.getuid()
        or path.stat().st_size > 32768
    ):
        raise InvalidGrant("请选择本机自己的 Google 桌面客户端 JSON。")
    obj = json.loads(path.read_text())
    app = obj.get("installed", {})
    if not app.get("client_id", "").endswith(
        ".apps.googleusercontent.com"
    ) or not app.get("client_secret"):
        raise InvalidGrant("需要 Desktop app 类型，不能使用 Web 或服务账号密钥。")
    return {
        "installed": {
            "auth_uri": AUTH,
            "token_uri": TOKEN,
            "client_id": app["client_id"],
            "client_secret": app["client_secret"],
            "redirect_uris": ["http://localhost"],
        }
    }


def authorize(config, account):
    # The default macOS Chrome alias can trigger an additional Automation prompt.
    # Launch the system-registered browser without scripting its windows.
    webbrowser.register(
        "tactile-chrome",
        None,
        webbrowser.BackgroundBrowser(["/usr/bin/open", "-a", "Google Chrome", "%s"]),
    )
    flow = InstalledAppFlow.from_client_config(
        config, scopes=[SCOPE], autogenerate_code_verifier=True
    )
    return flow.run_local_server(
        host="127.0.0.1",
        port=0,
        browser="tactile-chrome",
        authorization_prompt_message=None,
        timeout_seconds=600,
        success_message="Authorization returned to the local downloader. Check Terminal for account verification. You can close this tab.",
        access_type="offline",
        login_hint=account,
        prompt="consent",
        include_granted_scopes="false",
    )


def validate(access, account, client_id):
    if (
        not isinstance(access, str)
        or not access.startswith("ya29.")
        or len(access) > 8192
        or any(c.isspace() for c in access)
    ):
        raise InvalidGrant("无有效短期令牌。")
    with requests.post(
        "https://oauth2.googleapis.com/tokeninfo",
        data={"access_token": access},
        timeout=25,
        allow_redirects=False,
    ) as r:
        if r.status_code != 200:
            r.raise_for_status()
        info = r.json()
    if (
        set(info.get("scope", "").split()) != {SCOPE}
        or info.get("aud", info.get("audience")) != client_id
    ):
        raise InvalidGrant("授权范围或客户端不匹配，已停止。")
    with requests.get(
        "https://www.googleapis.com/drive/v3/about",
        params={"fields": "user(emailAddress)"},
        headers={"Authorization": "Bearer " + access},
        timeout=25,
        allow_redirects=False,
    ) as r:
        if r.status_code == 403:
            raise InvalidGrant("请检查该项目的 Drive API 和学校账号访问策略。")
        if r.status_code != 200:
            r.raise_for_status()
        email = r.json()["user"]["emailAddress"]
    if email.casefold() != account.casefold():
        raise InvalidGrant("账号与指定的 CMU 账号不符，已停止。")
    ttl = int(info["expires_in"])
    if not 0 < ttl <= 3700:
        raise InvalidGrant("令牌时间无效。")
    return ttl


class Broker:
    def __init__(self, credentials, account, client_id):
        if not credentials.refresh_token:
            raise InvalidGrant("未获得离线授权。")
        self.credentials = credentials
        self.account = account
        self.client_id = client_id
        self.expiry = 0
        self.generation = 0
        self.lock = threading.Lock()

    def lease(self, expired=None):
        with self.lock:
            if STOP.is_set():
                raise InterruptedError()
            if time.monotonic() + 240 >= self.expiry or expired == self.generation:
                if self.generation:
                    self.credentials.refresh(Request())
                ttl = validate(self.credentials.token, self.account, self.client_id)
                self.generation += 1
                self.expiry = time.monotonic() + ttl
                print("只读授权核验通过，本轮可用约", ttl // 60, "分钟。", flush=True)
            return self.credentials.token, self.generation


def dispatch(name, token):
    if name not in LANES:
        raise ValueError()
    with subprocess.Popen(
        ["/usr/bin/python3", "-EsBu", "mac_lane.py", name],
        stdin=subprocess.PIPE,
        start_new_session=True,
    ) as child:
        try:
            child.stdin.write((token + "\n").encode())
            child.stdin.close()
            del token
            while child.poll() is None:
                if STOP.wait(1):
                    os.killpg(child.pid, signal.SIGTERM)
                    break
            return child.wait()
        finally:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)


def run_lane(name, broker):
    expired = None
    failures = 0
    while not STOP.is_set():
        try:
            short, generation = broker.lease(expired)
            rc = dispatch(name, short)
            del short
            if rc == 0:
                print(name, "已完成。", flush=True)
                return
            if rc == 41:
                expired = generation
                failures = 0
                continue
            expired = None
        except (requests.ConnectionError, requests.Timeout, TransportError):
            pass
        except (
            InvalidGrant,
            RefreshError,
            requests.HTTPError,
            ValueError,
            OSError,
        ) as e:
            if not STOP.is_set():
                print(
                    str(e)
                    if isinstance(e, InvalidGrant)
                    else "需要检查本机授权或网络，已暂停。",
                    flush=True,
                )
            STOP.set()
            return
        failures += 1
        if failures >= 8:
            print(name, "多次重试失败，已暂停该通路并保留断点。", flush=True)
            return
        STOP.wait(min(180, 10 * 2 ** (failures - 1)))


def main():
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    logging.disable(logging.CRITICAL)
    os.chdir(Path(__file__).resolve().parent)
    lock = open(".oauth-run.lock", "a")  # noqa: SIM115 - retain exclusive lock for process lifetime
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    cfg = Path("desktop-client.json")
    if not cfg.exists():
        value = input(
            "请将下载的桌面 OAuth 客户端 JSON 文件拖入此处，回车继续（不粘贴令牌）> "
        )
        import shlex

        paths = shlex.split(value)
        if len(paths) != 1:
            raise InvalidGrant("请输入一个文件路径。")
        cfg = Path(paths[0]).expanduser()
    account = Path("account.txt").read_text().strip()
    config = desktop_config(cfg)
    print(
        "请在 Chrome 使用指定 CMU 账号确认 Google Drive 只读权限。\n授权范围是整个云端硬盘。程序只读取指定传感器数据集，用于重建与模型训练。\n下载至 5090 AFS 后经 TOS 转至 vePFS。只有短期访问令牌会发送到远端下载进程。\n刷新令牌仅保留在 Mac 进程内存中，关闭此窗口将停止自动续期。",
        flush=True,
    )
    broker = Broker(
        authorize(config, account), account, config["installed"]["client_id"]
    )
    broker.lease()
    for sig in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: STOP.set())
    with ThreadPoolExecutor(len(LANES)) as pool:
        list(pool.map(lambda lane: run_lane(lane, broker), LANES))
    print("自动续期已结束，已下载的数据和断点保留。")


if __name__ == "__main__":
    try:
        main()
    except InvalidGrant as exc:
        print(str(exc))
    except BlockingIOError:
        print("已有自动续传实例。")
    except Exception as exc:  # noqa: BLE001 - never print OAuth error details
        print("未完成授权或续传。错误类型", type(exc).__name__)
