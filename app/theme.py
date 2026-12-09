"""Tema visual dan komponen HTML kecil (kartu, lencana, batang probabilitas).

Semua teks dinamis di-escape sebelum masuk ke HTML. Tidak ada sumber daya
eksternal (font/CDN) supaya tampilan sama saat demo tanpa internet.
"""

from __future__ import annotations

import html

import streamlit as st

from . import config

CSS = """
<style>
:root{
  --brand:#0f766e; --brand-700:#115e59; --brand-50:#ecf6f5; --brand-100:#d3ebe8;
  --ink:#10262b; --muted:#5d7278; --line:#dde7e9; --bg:#f3f7f7; --card:#ffffff;
  --ok:#15803d; --ok-bg:#e7f6ec; --warn:#b45309; --warn-bg:#fdf1de;
  --bad:#b91c1c; --bad-bg:#fde8e8; --info:#1d4ed8; --info-bg:#e5edff;
}
.stApp{background:var(--bg);color:var(--ink);}
[data-testid="stHeader"]{background:rgba(255,255,255,.88);backdrop-filter:blur(8px);border-bottom:1px solid var(--line);}
[data-testid="stMainBlockContainer"]{max-width:1180px;padding-top:4.6rem;padding-bottom:4rem;}
#MainMenu,footer,.stAppDeployButton,[data-testid="stAppDeployButton"]{display:none !important;}
h1,h2,h3,h4{color:var(--ink);letter-spacing:-.01em;}

/* kartu */
[class*="st-key-card"]{background:var(--card);border:1px solid var(--line);border-radius:18px;
  padding:1.15rem 1.3rem;box-shadow:0 1px 2px rgba(16,38,43,.04),0 10px 28px rgba(16,38,43,.05);}
.card-title{font-weight:700;font-size:1.02rem;margin:0 0 .15rem 0;color:var(--ink);}
.card-sub{color:var(--muted);font-size:.86rem;margin:0 0 .6rem 0;}

/* header halaman */
.ph h1{font-size:1.65rem;font-weight:750;margin:0;padding:0;line-height:1.2;}
.ph p{color:var(--muted);margin:.25rem 0 0 0;font-size:.95rem;}

/* tombol dan input */
[data-testid="stBaseButton-primary"],[data-testid="stBaseButton-primaryFormSubmit"]{
  border-radius:12px;font-weight:650;min-height:2.7rem;
  box-shadow:0 6px 16px rgba(15,118,110,.22);transition:transform .08s ease,box-shadow .15s ease;}
[data-testid="stBaseButton-primary"]:hover,[data-testid="stBaseButton-primaryFormSubmit"]:hover{
  transform:translateY(-1px);box-shadow:0 10px 22px rgba(15,118,110,.28);}
[data-testid="stBaseButton-secondary"],[data-testid="stBaseButton-secondaryFormSubmit"]{border-radius:12px;font-weight:600;}
[data-baseweb="input"],[data-baseweb="select"]>div,[data-baseweb="textarea"]{border-radius:12px !important;}
button[data-baseweb="tab"]{font-weight:650;}
[data-testid="stFileUploaderDropzone"]{border-radius:16px;border:2px dashed var(--brand-100);background:var(--brand-50);}
[data-testid="stDataFrame"]{border-radius:14px;overflow:hidden;border:1px solid var(--line);}

/* lencana */
.badge{display:inline-flex;align-items:center;gap:.35rem;padding:.2rem .65rem;border-radius:999px;
  font-size:.78rem;font-weight:650;line-height:1.4;white-space:nowrap;}
.b-ok{background:var(--ok-bg);color:var(--ok);} .b-warn{background:var(--warn-bg);color:var(--warn);}
.b-bad{background:var(--bad-bg);color:var(--bad);} .b-info{background:var(--info-bg);color:var(--info);}
.b-neutral{background:#eef2f3;color:#46585d;} .b-brand{background:var(--brand-50);color:var(--brand-700);}

/* KPI */
.kpi{background:var(--card);border:1px solid var(--line);border-radius:18px;padding:1rem 1.15rem;
  box-shadow:0 1px 2px rgba(16,38,43,.04),0 10px 28px rgba(16,38,43,.05);height:100%;}
.kpi-top{display:flex;align-items:center;justify-content:space-between;color:var(--muted);font-size:.84rem;font-weight:600;}
.kpi-ico{width:34px;height:34px;border-radius:10px;display:flex;align-items:center;justify-content:center;}
.kpi-ico svg{width:18px;height:18px;stroke:currentColor;fill:none;stroke-width:2;stroke-linecap:round;stroke-linejoin:round;}
.kpi-val{font-size:1.9rem;font-weight:760;margin:.35rem 0 .1rem 0;color:var(--ink);letter-spacing:-.02em;line-height:1.15;}
.kpi-sub{color:var(--muted);font-size:.8rem;}
.t-brand{background:var(--brand-50);color:var(--brand);} .t-ok{background:var(--ok-bg);color:var(--ok);}
.t-warn{background:var(--warn-bg);color:var(--warn);} .t-bad{background:var(--bad-bg);color:var(--bad);}
.t-info{background:var(--info-bg);color:var(--info);}

/* langkah analisis */
.steps{display:flex;gap:.5rem;margin:.2rem 0 1rem 0;flex-wrap:wrap;}
.step{display:flex;align-items:center;gap:.5rem;padding:.4rem .85rem .4rem .45rem;border-radius:999px;
  background:#fff;border:1px solid var(--line);color:var(--muted);font-size:.84rem;font-weight:600;}
.step i{font-style:normal;width:22px;height:22px;border-radius:50%;background:#eef2f3;color:#46585d;
  display:flex;align-items:center;justify-content:center;font-size:.75rem;}
.step.on{border-color:var(--brand);color:var(--brand-700);background:var(--brand-50);}
.step.on i{background:var(--brand);color:#fff;} .step.done i{background:var(--ok);color:#fff;}

/* batang probabilitas */
.prow{margin:.55rem 0;} .prow-head{display:flex;justify-content:space-between;align-items:baseline;font-size:.92rem;}
.prow-name{display:flex;align-items:center;gap:.5rem;font-weight:600;} .dot{width:10px;height:10px;border-radius:50%;display:inline-block;}
.prow-pct{font-variant-numeric:tabular-nums;font-weight:700;}
.track{height:10px;border-radius:999px;background:#e9eff0;overflow:hidden;margin-top:.3rem;}
.fill{height:100%;border-radius:999px;}
.prow.top .prow-head{font-size:1.05rem;} .prow.top .track{height:14px;}

/* meter kualitas */
.meter{margin:.6rem 0 .9rem 0;} .meter-head{display:flex;justify-content:space-between;font-size:.86rem;font-weight:600;}
.meter-head span:last-child{font-variant-numeric:tabular-nums;color:var(--muted);font-weight:650;}
.mtrack{position:relative;height:10px;border-radius:999px;margin-top:.4rem;}
.mpin{position:absolute;top:-4px;width:4px;height:18px;border-radius:3px;background:var(--ink);transform:translateX(-50%);}
.meter-note{color:var(--muted);font-size:.76rem;margin-top:.25rem;}

/* hasil utama */
.result-hero{border-radius:18px;padding:1.1rem 1.25rem;border:1px solid var(--line);background:linear-gradient(180deg,#fff,#f8fbfb);}
.result-label{color:var(--muted);font-size:.8rem;font-weight:650;text-transform:uppercase;letter-spacing:.06em;}
.result-name{font-size:1.75rem;font-weight:780;letter-spacing:-.02em;margin:.1rem 0 .3rem 0;}
.notice{border-radius:14px;padding:.75rem .95rem;font-size:.9rem;display:flex;gap:.6rem;align-items:flex-start;margin:.5rem 0;}
.nico{flex:0 0 18px;width:18px;height:18px;display:block;margin-top:2px;}
.nico svg{width:18px;height:18px;stroke:currentColor;fill:none;stroke-width:2;stroke-linecap:round;stroke-linejoin:round;}
.n-warn{background:var(--warn-bg);color:#7c3a06;} .n-bad{background:var(--bad-bg);color:#7f1d1d;}
.n-info{background:var(--info-bg);color:#1e3a8a;} .n-ok{background:var(--ok-bg);color:#14532d;}
.disclaimer{border:1px dashed #e3b4b4;background:#fff7f7;color:#7f1d1d;border-radius:12px;padding:.6rem .85rem;font-size:.85rem;font-weight:600;}

/* kosong */
.empty{text-align:center;padding:2.2rem 1rem;color:var(--muted);}
.empty .big{width:64px;height:64px;border-radius:20px;margin:0 auto .8rem auto;background:var(--brand-50);color:var(--brand);
  display:flex;align-items:center;justify-content:center;}
.empty .big svg{width:30px;height:30px;stroke:currentColor;fill:none;stroke-width:1.8;stroke-linecap:round;stroke-linejoin:round;}
.empty h4{margin:.1rem 0 .3rem 0;color:var(--ink);}

/* halaman masuk */
.hero{position:relative;overflow:hidden;border-radius:26px;padding:2.4rem 2.3rem;color:#fff;min-height:540px;
  background:linear-gradient(150deg,#08504b 0%,#0f766e 52%,#17a399 118%);box-shadow:0 24px 50px rgba(15,118,110,.28);}
.hero::before{content:"";position:absolute;width:420px;height:420px;border-radius:50%;right:-140px;top:-150px;background:rgba(255,255,255,.08);}
.hero::after{content:"";position:absolute;width:300px;height:300px;border-radius:50%;left:-110px;bottom:-130px;background:rgba(255,255,255,.07);}
.hero>*{position:relative;z-index:1;}
.brand-row{display:flex;align-items:center;gap:.75rem;margin-bottom:2rem;}
.brand-mark{width:46px;height:46px;border-radius:14px;background:rgba(255,255,255,.16);display:flex;align-items:center;justify-content:center;border:1px solid rgba(255,255,255,.25);}
.brand-mark svg{width:26px;height:26px;stroke:#fff;fill:none;stroke-width:2;stroke-linecap:round;stroke-linejoin:round;}
.brand-name{font-size:1.3rem;font-weight:780;letter-spacing:-.01em;}
.hero h2{color:#fff;font-size:2rem;line-height:1.2;margin:0 0 .8rem 0;font-weight:780;}
.hero p.lead{color:rgba(255,255,255,.88);font-size:1.02rem;margin:0 0 1.6rem 0;max-width:30rem;}
.feat{display:flex;gap:.8rem;align-items:flex-start;margin:.95rem 0;}
.feat .fi{flex:0 0 36px;height:36px;border-radius:11px;background:rgba(255,255,255,.14);display:flex;align-items:center;justify-content:center;}
.feat .fi svg{width:18px;height:18px;stroke:#fff;fill:none;stroke-width:2;stroke-linecap:round;stroke-linejoin:round;}
.feat b{display:block;font-size:.98rem;} .feat span{color:rgba(255,255,255,.8);font-size:.86rem;}
.hero-foot{margin-top:1.8rem;padding:.7rem .95rem;border-radius:14px;background:rgba(0,0,0,.18);font-size:.82rem;color:rgba(255,255,255,.88);}
.login-h{font-size:1.5rem;font-weight:780;margin:0;} .login-p{color:var(--muted);margin:.2rem 0 .6rem 0;font-size:.93rem;}
</style>
"""

ICONS = {
    "activity": '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>',
    "check": '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>',
    "camera": '<path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/><circle cx="12" cy="13" r="4"/>',
    "x": '<circle cx="12" cy="12" r="10"/><line x1="15" y1="9" x2="9" y2="15"/><line x1="9" y1="9" x2="15" y2="15"/>',
    "eye": '<path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"/><circle cx="12" cy="12" r="3"/>',
    "layers": '<polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/>',
    "plus": '<path d="M12 5v14M5 12h14"/>',
    "inbox": '<polyline points="22 12 16 12 14 15 10 15 8 12 2 12"/><path d="M5.45 5.11L2 12v6a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2v-6l-3.45-6.89A2 2 0 0 0 16.76 4H7.24a2 2 0 0 0-1.79 1.11z"/>',
    "alert": '<path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/>',
    "info": '<circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/>',
}


def icon(name: str) -> str:
    return f'<svg viewBox="0 0 24 24" aria-hidden="true">{ICONS[name]}</svg>'


def esc(value) -> str:
    return html.escape("" if value is None else str(value))


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def html_block(markup: str) -> None:
    """Tampilkan HTML tanpa indentasi supaya tidak dianggap blok kode Markdown."""
    st.markdown("".join(line.strip() for line in markup.splitlines()), unsafe_allow_html=True)


def badge(text: str, tone: str = "neutral") -> str:
    return f'<span class="badge b-{tone}">{esc(text)}</span>'


def kpi_card(label: str, value: str, sub: str = "", tone: str = "brand", icon_name: str = "activity") -> str:
    return (
        f'<div class="kpi"><div class="kpi-top"><span>{esc(label)}</span>'
        f'<span class="kpi-ico t-{tone}">{icon(icon_name)}</span></div>'
        f'<div class="kpi-val">{esc(value)}</div><div class="kpi-sub">{esc(sub)}</div></div>'
    )


def steps_html(current: int) -> str:
    labels = ["Data pasien", "Foto lesi", "Hasil analisis", "Simpan ke riwayat"]
    parts = []
    for index, label in enumerate(labels, start=1):
        state = "done" if index < current else "on" if index == current else ""
        mark = "&#10003;" if state == "done" else str(index)
        parts.append(f'<div class="step {state}"><i>{mark}</i>{esc(label)}</div>')
    return f'<div class="steps">{"".join(parts)}</div>'


def prob_bars(preds: list[tuple[str, float]]) -> str:
    rows = []
    for rank, (name, probability) in enumerate(preds):
        color = config.CLASS_COLOR.get(name, config.CLASS_COLOR["psoriasis"])
        pct = probability * 100
        rows.append(
            f'<div class="prow{" top" if rank == 0 else ""}"><div class="prow-head">'
            f'<span class="prow-name"><span class="dot" style="background:{color}"></span>{esc(config.class_label(name))}</span>'
            f'<span class="prow-pct">{pct:.1f}%</span></div>'
            f'<div class="track"><div class="fill" style="width:{max(pct, 1.5):.1f}%;background:{color}"></div></div></div>'
        )
    return "".join(rows)


def meter(label: str, value: float, vmax: float, bad_until: float, warn_until: float, note: str = "") -> str:
    """Batang ukur dengan zona merah/kuning/hijau dan penanda nilai."""
    a = min(bad_until / vmax * 100, 100)
    b = min(warn_until / vmax * 100, 100)
    pos = min(max(value / vmax * 100, 0), 100)
    track = (f"linear-gradient(90deg,#fca5a5 0 {a:.1f}%,#fde68a {a:.1f}% {b:.1f}%,#86efac {b:.1f}% 100%)")
    return (
        f'<div class="meter"><div class="meter-head"><span>{esc(label)}</span><span>{value:.1f}</span></div>'
        f'<div class="mtrack" style="background:{track}"><div class="mpin" style="left:{pos:.1f}%"></div></div>'
        f'<div class="meter-note">{esc(note)}</div></div>'
    )


def notice(text: str, tone: str = "info", icon_name: str = "info") -> str:
    return (f'<div class="notice n-{tone}"><span class="nico">{icon(icon_name)}</span>'
            f'<span>{esc(text)}</span></div>')


def empty_state(title: str, text: str, icon_name: str = "inbox") -> str:
    return (f'<div class="empty"><div class="big">{icon(icon_name)}</div><h4>{esc(title)}</h4><div>{esc(text)}</div></div>')


def page_header(title: str, subtitle: str = "") -> None:
    """Judul halaman + menu akun di kanan atas."""
    from .session import logout

    user = st.session_state.get("user") or {}
    left, right = st.columns([5, 1.6], vertical_alignment="center")
    with left:
        html_block(f'<div class="ph"><h1>{esc(title)}</h1><p>{esc(subtitle)}</p></div>')
    with right:
        with st.popover(user.get("full_name", "Akun"), icon=":material/account_circle:", width="stretch"):
            st.caption(f"Masuk sebagai **{user.get('username', '-')}** ({user.get('role', '-')})")
            if st.button("Keluar", icon=":material/logout:", key=f"logout_{title}", width="stretch"):
                logout()
                st.rerun()
