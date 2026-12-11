"""Perintah pengelolaan lokal untuk aplikasi dokter.

    python -m app.manage create-user                 # buat akun dokter (interaktif)
    python -m app.manage demo-user                   # akun demo, kata sandi acak di instance/demo_login.txt
    python -m app.manage demo-cases --images-root .. # isi dasbor dengan kasus contoh dari foto uji SD-198

Kasus contoh ditandai source='contoh' dan tampil sebagai "Contoh SD-198 (bukan pasien)".
Prediksinya asli (model final dijalankan pada foto uji); diagnosis acuannya adalah
label dataset, bukan diagnosis dokter.
"""

from __future__ import annotations

import argparse
import getpass
import logging
import random
import secrets
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
from PIL import Image

from . import auth, config, db

DEMO_USERNAME = "demo"


def cmd_create_user(args) -> int:
    db.init_db()
    full_name = args.name or input("Nama lengkap dan gelar: ")
    username = args.username or input("Nama pengguna: ")
    password = getpass.getpass("Kata sandi: ")
    ok, message = auth.register(username, full_name, password, getpass.getpass("Ulangi kata sandi: "))
    print(message)
    return 0 if ok else 1


def cmd_demo_user(args) -> int:
    db.init_db()
    if db.get_user(DEMO_USERNAME) and config.DEMO_LOGIN_FILE.exists() and not (args.reset or args.password):
        print(f"Akun demo sudah ada. Kredensial ada di {config.DEMO_LOGIN_FILE}")
        return 0
    password = args.password or secrets.token_urlsafe(12)
    existing = db.get_user(DEMO_USERNAME)
    if existing:
        db.set_password_hash(existing["id"], auth.hash_password(password))
    else:
        db.create_user(DEMO_USERNAME, "dr. Demo (akun contoh)", auth.hash_password(password), role="dokter")
    config.DEMO_LOGIN_FILE.write_text(
        f"Akun demo {config.APP_NAME} (hanya untuk komputer ini)\nnama pengguna: {DEMO_USERNAME}\nkata sandi: {password}\n",
        encoding="utf-8",
    )
    print(f"Akun demo siap. Kredensial disimpan di {config.DEMO_LOGIN_FILE}")
    return 0


def cmd_demo_cases(args) -> int:
    from . import engine  # impor di sini: butuh model dan PyTorch

    db.init_db()
    user = db.get_user(args.username)
    if user is None:
        print(f"Akun '{args.username}' belum ada. Jalankan demo-user atau create-user dulu.")
        return 1
    existing = db.list_cases(user["id"])
    if not existing.empty and (existing["source"] == "contoh").any():
        if not args.replace:
            print("Kasus contoh sudah ada untuk akun ini. Pakai --replace untuk mengganti.")
            return 1
        for case_id in existing[existing["source"] == "contoh"]["id"]:
            db.delete_case(int(case_id))

    split = pd.read_csv(config.ROOT / "ProjectML_Kulit" / "results_sd198_cleaned" / "split.csv")
    test = split[split["split"] == "test"].reset_index(drop=True)
    if args.limit:
        test = test.sample(n=min(args.limit, len(test)), random_state=42).reset_index(drop=True)

    models, _classes, _device = engine.get_models()
    if not engine.has_final_model(models):
        print("Model final belum ada di models/. Letakkan convnext_tiny_s2_best.pt dulu.")
        return 1
    names = engine.legacy.FINAL_ENSEMBLE if engine.legacy.has_final_ensemble(models) else ("convnext_tiny",)
    rng = random.Random(42)
    today = datetime.now().astimezone().replace(hour=0, minute=0, second=0, microsecond=0)
    added = 0
    for index, row in test.iterrows():
        path = Path(args.images_root) / row["path"].replace("\\", "/")
        if not path.is_file():
            continue
        with Image.open(path) as opened:
            image = opened.convert("RGB")
        result = engine.analyze(image, names, with_cam=False)
        when = today - timedelta(days=rng.randint(0, 13), hours=-rng.randint(8, 16), minutes=-rng.randint(0, 59))
        when = min(when, datetime.now().astimezone() - timedelta(minutes=1))
        info = result["quality"]
        base = dict(user_id=user["id"], created_at=when.isoformat(timespec="seconds"), source="contoh",
                    patient_code=f"SD198-{index + 1:03d}", quality_status=info["status"],
                    quality_action=info["action"], brightness=info["brightness"], sharpness=info["sharpness"])
        if result["rejected"]:
            db.insert_case(status="ditolak", **base)
        else:
            top, probability = result["preds"][0]
            db.insert_case(status="dianalisis", model_key="+".join(names), top_class=top, top_prob=probability,
                           probs=dict(result["preds"]), final_dx=row["kelas"], final_dx_by="label dataset",
                           final_dx_at=when.isoformat(timespec="seconds"), **base)
        added += 1
    print(f"{added} kasus contoh ditambahkan untuk '{args.username}'.")
    return 0 if added else 1


def main(argv: list[str] | None = None) -> int:
    logging.getLogger("streamlit").setLevel(logging.ERROR)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("create-user", help="buat akun dokter")
    p.add_argument("--name")
    p.add_argument("--username")
    p.set_defaults(func=cmd_create_user)
    p = sub.add_parser("demo-user", help="buat akun demo dengan kata sandi acak")
    p.add_argument("--reset", action="store_true", help="buat ulang kata sandi")
    p.add_argument("--password", help="tetapkan kata sandi demo sendiri (hanya untuk akun demo lokal)")
    p.set_defaults(func=cmd_demo_user)
    p = sub.add_parser("demo-cases", help="isi dasbor dengan kasus contoh dari foto uji SD-198")
    p.add_argument("--images-root", default=str(config.ROOT), help="folder yang berisi ProjectML_Kulit/images_sd198")
    p.add_argument("--username", default=DEMO_USERNAME)
    p.add_argument("--limit", type=int, default=0, help="jumlah foto (0 = semua 115 foto uji)")
    p.add_argument("--replace", action="store_true")
    p.set_defaults(func=cmd_demo_cases)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
