"""
Standalone Runner for Google Colab CLI (`colab exec -s nds -f run_colab_backtest.py`)
Runs NDS dual-timeframe (M30 / M1) CSV backtest without requiring full Django setup.
"""
import argparse
import importlib.util
import os
import sys
import types
import zipfile


def _install_django_stubs() -> None:
    django_mod = types.ModuleType("django")
    core_mod = types.ModuleType("django.core")
    mgmt_mod = types.ModuleType("django.core.management")
    base_mod = types.ModuleType("django.core.management.base")

    class CommandError(Exception):
        pass

    class _Style:
        @staticmethod
        def SUCCESS(msg: str) -> str:
            return msg

    class _Stdout:
        @staticmethod
        def write(msg: str) -> None:
            print(msg, flush=True)

    class BaseCommand:
        style = _Style()
        stdout = _Stdout()

    base_mod.CommandError = CommandError
    base_mod.BaseCommand = BaseCommand
    sys.modules["django"] = django_mod
    sys.modules["django.core"] = core_mod
    sys.modules["django.core.management"] = mgmt_mod
    sys.modules["django.core.management.base"] = base_mod


def _clear_stale_modules() -> None:
    prefixes = ("nds_bot", "bot_app", "colab_cmd_pkg")
    for name in list(sys.modules.keys()):
        if any(name == p or name.startswith(p + ".") for p in prefixes):
            sys.modules.pop(name, None)


def _install_bot_and_dva_stubs() -> None:
    # 1) Stub برای bot_app.services.mt5_service (در بکتست CSV نیاز به MT5 نیست)
    bot_app_mod = types.ModuleType("bot_app")
    services_mod = types.ModuleType("bot_app.services")
    mt5_svc_mod = types.ModuleType("bot_app.services.mt5_service")

    def _get_broker_spread_price(*args, **kwargs):
        return 0.0

    mt5_svc_mod._get_broker_spread_price = _get_broker_spread_price
    services_mod.mt5_service = mt5_svc_mod
    bot_app_mod.services = services_mod

    sys.modules["bot_app"] = bot_app_mod
    sys.modules["bot_app.services"] = services_mod
    sys.modules["bot_app.services.mt5_service"] = mt5_svc_mod

    # 2) لود واقعی nds_bot.dva_ar_engine در صورت وجود، در غیر این صورت stub کامل‌تر
    for candidate in ("/content/nds_bot/dva_ar_engine.py", "/content/dva_ar_engine.py"):
        if os.path.isfile(candidate):
            spec = importlib.util.spec_from_file_location("nds_bot.dva_ar_engine", candidate)
            mod = importlib.util.module_from_spec(spec)
            sys.modules["nds_bot.dva_ar_engine"] = mod
            spec.loader.exec_module(mod)
            if hasattr(mod, "DVAARConfig") and hasattr(mod, "DVAARRiskEngine"):
                return

    dva_mod = types.ModuleType("nds_bot.dva_ar_engine")

    class DVAARConfig:
        def __init__(self, **kwargs):
            self.yz_window = int(kwargs.get("yz_window", 20))
            self.tail_mult = float(kwargs.get("tail_mult", 1.5))
            self.risk_pct = float(kwargs.get("risk_pct", 0.01))
            self.min_lot = float(kwargs.get("min_lot", 0.01))
            self.max_lot = float(kwargs.get("max_lot", 10.0))
            for k, v in kwargs.items():
                setattr(self, k, v)

    class DVAARRiskEngine:
        def __init__(self, config=None, **kwargs):
            self.cfg = config if (config is not None and not callable(config)) else DVAARConfig(**kwargs)
            self.config = self.cfg

        def assess(self, *args, **kwargs):
            return types.SimpleNamespace(allowed=True, multiplier=1.0, reason="stub")

        def evaluate(self, *args, **kwargs):
            return types.SimpleNamespace(allowed=True, multiplier=1.0, reason="stub")

        def __getattr__(self, name):
            def _fallback(*args, **kwargs):
                return 1.0
            return _fallback

    def yang_zhang_sigma(candles, window=20, *args, **kwargs):
        if not candles:
            return 0.0
        closes = [getattr(c, "close", 0.0) for c in candles[-window:]]
        if len(closes) < 2:
            return 0.0
        mean_p = sum(closes) / len(closes)
        if mean_p == 0:
            return 0.0
        diffs = [(closes[i] - closes[i - 1]) / max(abs(closes[i - 1]), 1e-12) for i in range(1, len(closes))]
        var = sum(d * d for d in diffs) / len(diffs)
        return var ** 0.5

    dva_mod.DVAARConfig = DVAARConfig
    dva_mod.DVAARRiskEngine = DVAARRiskEngine
    dva_mod.yang_zhang_sigma = yang_zhang_sigma
    sys.modules["nds_bot.dva_ar_engine"] = dva_mod


def _register_nds_engine_alias() -> None:
    if "nds_bot.nds_engine" in sys.modules:
        return
    for candidate in ("/content/nds_bot/nds_engine.py", "/content/nds_engine.py"):
        if os.path.isfile(candidate):
            spec = importlib.util.spec_from_file_location("nds_bot.nds_engine", candidate)
            mod = importlib.util.module_from_spec(spec)
            sys.modules["nds_bot.nds_engine"] = mod
            spec.loader.exec_module(mod)

            # محافظت در برابر اینکه dva_engine.cfg به هر دلیل callable یا فاقد yz_window باشد
            bot_cls = getattr(mod, "NDSM30Bot", None)
            if bot_cls is not None and not getattr(bot_cls, "_colab_dva_patched", False):
                orig_init = bot_cls.__init__

                def _patched_init(self, *args, **kwargs):
                    orig_init(self, *args, **kwargs)
                    dva = getattr(self, "dva_engine", None)
                    if dva is not None:
                        cfg = getattr(dva, "cfg", None)
                        if cfg is None or callable(cfg) or not hasattr(cfg, "yz_window"):
                            dva.cfg = types.SimpleNamespace(
                                yz_window=20,
                                tail_mult=1.5,
                                risk_pct=0.01,
                                min_lot=0.01,
                                max_lot=10.0,
                            )

                bot_cls.__init__ = _patched_init
                bot_cls._colab_dva_patched = True
            return
    raise FileNotFoundError("nds_engine.py not found in /content or /content/nds_bot")


def _ensure_csv_ready(csv_path: str, zip_fallback: str = "/content/data.zip") -> str:
    if os.path.isfile(csv_path):
        return csv_path

    if os.path.isfile(zip_fallback):
        print(f"Extracting {zip_fallback} -> /content/", flush=True)
        with zipfile.ZipFile(zip_fallback, "r") as zf:
            zf.extractall("/content/")
        if os.path.isfile(csv_path):
            return csv_path
        for root, _, files in os.walk("/content"):
            for name in files:
                if name.lower().endswith(".csv"):
                    found = os.path.join(root, name)
                    print(f"Using extracted CSV: {found}", flush=True)
                    return found

    raise FileNotFoundError(
        f"CSV not found at {csv_path} and no fallback zip at {zip_fallback}."
    )


def main() -> None:
    for p in ("/content", "/content/nds_bot"):
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)

    _clear_stale_modules()

    nds_pkg = types.ModuleType("nds_bot")
    nds_pkg.__path__ = [p for p in ("/content/nds_bot", "/content") if os.path.isdir(p)]
    sys.modules["nds_bot"] = nds_pkg

    _install_django_stubs()
    _install_bot_and_dva_stubs()
    _register_nds_engine_alias()

    pkg_mod = types.ModuleType("colab_cmd_pkg")
    pkg_mod.__path__ = ["/content"]
    sys.modules["colab_cmd_pkg"] = pkg_mod

    core_spec = importlib.util.spec_from_file_location(
        "colab_cmd_pkg.nds_backtest_core",
        "/content/nds_backtest_core.py",
    )
    core_mod = importlib.util.module_from_spec(core_spec)
    sys.modules["colab_cmd_pkg.nds_backtest_core"] = core_mod
    core_spec.loader.exec_module(core_mod)

    csv_spec = importlib.util.spec_from_file_location(
        "colab_cmd_pkg.backtest_nds_csv",
        "/content/backtest_nds_csv.py",
    )
    csv_mod = importlib.util.module_from_spec(csv_spec)
    sys.modules["colab_cmd_pkg.backtest_nds_csv"] = csv_mod
    csv_spec.loader.exec_module(csv_mod)
    Command = csv_mod.Command

    csv_path = _ensure_csv_ready("/content/data.csv")
    os.makedirs("/content/backtest_states", exist_ok=True)
    os.makedirs("/content/backtest_reports", exist_ok=True)

    cmd = Command()
    parser = argparse.ArgumentParser(add_help=False)
    cmd.add_arguments(parser)

    argv = [
        "--symbol", os.environ.get("NDS_SYMBOL", "XAUUSD"),
        "--csv", csv_path,
        "--spread-points", os.environ.get("NDS_SPREAD", "0.20"),
        "--slippage-points", os.environ.get("NDS_SLIPPAGE", "0.05"),
        "--commission-per-lot", os.environ.get("NDS_COMMISSION", "7.0"),
        "--oos-ratio", os.environ.get("NDS_OOS_RATIO", "0.30"),
        "--wf-folds", os.environ.get("NDS_WF_FOLDS", "4"),
        "--runtime-state", "/content/backtest_states/nds_runtime_XAUUSD_state.json",
        "--output", "/content/nds_csv_report.html",
        "--no-browser",
    ]
    if os.environ.get("NDS_BARS"):
        argv.extend(["--bars", os.environ["NDS_BARS"]])
    if os.environ.get("NDS_TRAIN_META", "1") == "1":
        argv.append("--train-meta-model")

    args = vars(parser.parse_args(argv))
    cmd.handle(**args)


if __name__ == "__main__":
    main()
