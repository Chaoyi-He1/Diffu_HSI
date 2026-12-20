"""Build the Phase 3c / 3d / 3e results page (Chinese) from the once-written reports.

Most numbers on the page are read from results/residual_warmstart/sensor/report__p3c_downsample_DT.json,
report__p3c_downsample_DT_ep100.json, report__p3d_two_domains.json, report__p3d_centre_control.json,
report__p3e_mixture_prior.json, report__p3s_seed_repeat.json and diag__p3e_monitoring.json; D_X / D_M at matched seeds is
computed here from the eval records (p3e_X, p3d_M, p3s_X, p3s_M). Typed by hand, and
listed in the page's footer: SEED, the B-track d = 4 regressor's seed-to-seed difference (seed 43 against 42, mean per-cube
log ratio on the 50 test cubes -0.0164 at the selected epoch 17 and -0.0039 at epoch 100, -0.0048 on all 200 cubes; records
results/residual_warmstart/eval/regress/d4/*__checkpoint_epoch_{17,100}__direct.json); selected epochs and training times
(training logs); and the facts from the independent verification of 2026-12-19 (3d results note, section 9): 11 of 12 runs,
the scale-map weight ratio, the post hoc aggregations, the 36 re-run values and the L recheck; and from the checks of the
Phase 3e and seed-repeat results (their results notes): the routing shares in training, the Fieller / simulation statements on
the flower share, the post hoc seed combinations of Q2 / QX2 and the 40 dB pattern of the flower centre part.

    python docs/analysis/phase3cd_page/build_page.py            # writes docs/phase3cd_results.zh.html
"""
import argparse
import html
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
SENSOR = os.path.join(REPO, 'results', 'residual_warmstart', 'sensor')
sys.path.insert(0, os.path.join(REPO, 'scripts'))
from paired_stats import cluster_se  # noqa: E402

MINUS = '−'


def load(name):
    with open(os.path.join(SENSOR, name)) as f:
        return json.load(f)


def num(x, d=3):
    return f'{x:.{d}f}'.replace('-', MINUS)


def signed(x, d=3):
    return ('+' if x >= 0 else MINUS) + f'{abs(x):.{d}f}'


def pct(ratio):
    """ratio -> signed percent change, e.g. 1.2 -> '+20 %'."""
    v = (ratio - 1) * 100
    return ('+' if v >= 0 else MINUS) + f'{abs(v):.0f} %'


def band(p):
    """exp(log -+ 2 se) of a report entry."""
    return math.exp(p['log'] - 2 * p['se']), math.exp(p['log'] + 2 * p['se'])


def ratio_cell(p):
    lo, hi = band(p)
    return f'{num(p["ratio"])} <span class="iv">{num(lo, 2)}–{num(hi, 2)}</span>'


def esc(s):
    return html.escape(str(s), quote=True)


def table(head, rows, cls='t', numcols=()):
    out = [f'<div class="tbl"><table class="{cls}"><thead><tr>' + ''.join(f'<th>{h}</th>' for h in head) + '</tr></thead><tbody>']
    for r in rows:
        out.append('<tr>' + ''.join(('<td class="num">' if i in numcols else '<td>') + f'{c}</td>' for i, c in enumerate(r)) + '</tr>')
    out.append('</tbody></table></div>')
    return ''.join(out)


def key(var, text):
    return f'<span class="vk"><i style="background:var({var})"></i>{text}</span>'


# ---------------------------------------------------------------- charts (static SVG, colours from the page tokens)

def bar_chart(groups, series, xmax, xticks, unit):
    """Horizontal grouped bars. groups: [(label, {series key: value})]; series: [(key, name, colour var)]."""
    W, left, right, top = 820, 150, 64, 6
    t, gap, pitch = 14, 2, 70
    gh = len(series) * t + (len(series) - 1) * gap
    ph = len(groups) * pitch
    H = top + ph + 44
    sx = (W - left - right) / xmax
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{esc(unit)}">']
    for v in xticks:
        x = left + v * sx
        o.append(f'<line class="grid" x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top + ph}"/>')
        o.append(f'<text class="ax" x="{x:.1f}" y="{top + ph + 16}" text-anchor="middle">{v}</text>')
    o.append(f'<text class="ax" x="{left + (W - left - right) / 2:.1f}" y="{top + ph + 36}" text-anchor="middle">{esc(unit)}</text>')
    for g, (label, vals) in enumerate(groups):
        y0 = top + g * pitch + (pitch - gh) / 2
        tip = dict(h=label, r=[[c, n, num(vals[k]) + ' %'] for k, n, c in series])
        o.append('<g class="grp">')
        o.append(f'<rect class="bg" x="0" y="{top + g * pitch + 2}" width="{W}" height="{pitch - 4}" rx="6"/>')
        o.append(f'<text class="gl" x="{left - 12}" y="{y0 + gh / 2 + 4.5:.1f}" text-anchor="end">{esc(label)}</text>')
        for i, (k, _, c) in enumerate(series):
            y, w, r = y0 + i * (t + gap), vals[k] * sx, 4
            o.append(f'<path d="M{left},{y:.1f}h{w - r:.1f}a{r},{r} 0 0 1 {r},{r}v{t - 2 * r}a{r},{r} 0 0 1 -{r},{r}H{left}Z" fill="var({c})"/>')
            o.append(f'<text class="v" x="{left + w + 7:.1f}" y="{y + t / 2 + 4.2:.1f}">{num(vals[k], 2)}</text>')
        aria = label + '：' + '，'.join(f'{n} {num(vals[k], 2)} %' for k, n, _ in series)
        o.append(f'<rect class="hit" x="0" y="{top + g * pitch}" width="{W}" height="{pitch}" tabindex="0" role="img" '
                 f'aria-label="{esc(aria)}" data-tip="{esc(json.dumps(tip, ensure_ascii=False))}"/>')
        o.append('</g>')
    o.append(f'<line class="axis" x1="{left}" y1="{top}" x2="{left}" y2="{top + ph}"/>')
    o.append('</svg>')
    return ''.join(o)


def ratio_chart(panels, series, ylo, yhi, yticks, ref_label, ref_side, xs, xtitle, aria):
    """Small multiples on one y scale. panels: [(title, {series key: [report entry per x]})]; series: [(key, name, colour var, dashed)]."""
    W, left, gapw, right, top, ph = 820, 48, 80, 70, 34, 200
    pw = (W - left - gapw * (len(panels) - 1) - right) / len(panels)
    H = top + ph + 50
    bw = pw / len(xs)
    Y = lambda v: top + (yhi - v) / (yhi - ylo) * ph
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{esc(aria)}">']
    for pi, (title, data) in enumerate(panels):
        x0 = left + pi * (pw + gapw)
        X = lambda i: x0 + (i + .5) * bw
        o.append(f'<text class="pt" x="{x0:.1f}" y="{top - 14}">{esc(title)}</text>')
        for v in yticks:
            o.append(f'<line class="grid" x1="{x0:.1f}" y1="{Y(v):.1f}" x2="{x0 + pw:.1f}" y2="{Y(v):.1f}"/>')
            o.append(f'<text class="ax" x="{x0 - 8:.1f}" y="{Y(v) + 4:.1f}" text-anchor="end">{v:.1f}</text>')
        o.append(f'<line class="ref" x1="{x0:.1f}" y1="{Y(1):.1f}" x2="{x0 + pw:.1f}" y2="{Y(1):.1f}"/>')
        o.append(f'<text class="ax" x="{x0 + pw + 6:.1f}" y="{Y(1) + (13 if ref_side == "below" else -5):.1f}">{esc(ref_label)}</text>')
        for i, xl in enumerate(xs):
            o.append(f'<text class="ax" x="{X(i):.1f}" y="{top + ph + 17}" text-anchor="middle">{xl}</text>')
        o.append(f'<text class="ax" x="{x0 + pw / 2:.1f}" y="{top + ph + 38}" text-anchor="middle">{esc(xtitle)}</text>')
        off = {k: (j - (len(series) - 1) / 2) * 10 for j, (k, *_) in enumerate(series)}
        for k, name, c, dashed in series:
            pts = data[k]
            o.append('<polyline class="ln' + (' dsh' if dashed else '') + f'" stroke="var({c})" points="' +
                     ' '.join(f'{X(i) + off[k]:.1f},{Y(p["ratio"]):.1f}' for i, p in enumerate(pts)) + '"/>')
        for k, name, c, dashed in series:
            for i, p in enumerate(data[k]):
                lo, hi = band(p)
                x = X(i) + off[k]
                o.append(f'<path class="eb" stroke="var({c})" d="M{x:.1f},{Y(lo):.1f}V{Y(hi):.1f}M{x - 4:.1f},{Y(lo):.1f}h8M{x - 4:.1f},{Y(hi):.1f}h8"/>')
            for i, p in enumerate(data[k]):
                o.append(f'<circle class="mk" cx="{X(i) + off[k]:.1f}" cy="{Y(p["ratio"]):.1f}" r="4.5" fill="var({c})"/>')
            last = data[k][-1]
            o.append(f'<text class="v" x="{X(len(xs) - 1) + 16:.1f}" y="{Y(last["ratio"]) + 4:.1f}">{num(last["ratio"], 2)}</text>')
        for i, xl in enumerate(xs):
            rows = []
            for k, name, c, _ in series:
                lo, hi = band(data[k][i])
                rows.append([c, name, f'{num(data[k][i]["ratio"], 2)}（{num(lo, 2)}–{num(hi, 2)}）'])
            head = f'{title.split("（")[0]} · {xl} dB'
            aria_c = head + '：' + '，'.join(f'{r[1]} {r[2]}' for r in rows)
            o.append('<g class="col">')
            o.append(f'<line class="xh" x1="{X(i):.1f}" y1="{top}" x2="{X(i):.1f}" y2="{top + ph}"/>')
            o.append(f'<rect class="hit" x="{x0 + i * bw:.1f}" y="{top}" width="{bw:.1f}" height="{ph}" tabindex="0" role="img" '
                     f'aria-label="{esc(aria_c)}" data-tip="{esc(json.dumps(dict(h=head, r=rows), ensure_ascii=False))}"/>')
            o.append('</g>')
    o.append('</svg>')
    return ''.join(o)


def legend(items):
    """items: [(name, colour var, kind)] with kind 'sq' (bars), 'ln' (line) or 'dash'."""
    out = ['<div class="legend">']
    for name, c, kind in items:
        if kind == 'sq':
            out.append(f'<span><i class="sq" style="background:var({c})"></i>{name}</span>')
        elif kind == 'dash':
            out.append(f'<span><i class="dash" style="border-top-color:var({c})"></i>{name}</span>')
        else:
            out.append(f'<span><i style="background:var({c})"></i>{name}</span>')
    out.append('</div>')
    return ''.join(out)


# ---------------------------------------------------------------- page

CSS = r"""
/* Layout: one 900px reading column; each result is a panel-card figure with a caption, then its table (the Phase 3 page's style). */
:root{
  --bg:#f3f5f8; --panel:#ffffff; --panel-2:#eaeef4; --ink:#141a24; --ink-2:#475164; --muted:#5f6b7e;
  --rule:#dbe1ea; --rule-strong:#a9b3c2;
  --accent:#2a78d6; --accent-bg:#e2edfb; --s2:#eb6834; --s3:#1baf7a; --de:#a2aab7;
  --good:#16733f; --good-bg:#dff2e6; --bad:#c43d3d; --bad-bg:#fbe4e4; --warn:#9a6700; --warn-bg:#fff1cc;
  --sans:"IBM Plex Sans","Noto Sans SC",system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
  --mono:"JetBrains Mono","Noto Sans SC",ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
}
@media (prefers-color-scheme: dark){
  :root:not([data-theme="light"]){
    color-scheme:dark;
    --bg:#0e1218; --panel:#161b23; --panel-2:#1c222c; --ink:#e8ecf2; --ink-2:#b3bccb; --muted:#8893a4;
    --rule:#29303b; --rule-strong:#4a5565;
    --accent:#3987e5; --accent-bg:#162840; --s2:#d95926; --s3:#199e70; --de:#5e6778;
    --good:#46b676; --good-bg:#15301f; --bad:#e66767; --bad-bg:#3b1b1b; --warn:#e2b84a; --warn-bg:#3a2f12;
  }
}
:root[data-theme="dark"]{
  color-scheme:dark;
  --bg:#0e1218; --panel:#161b23; --panel-2:#1c222c; --ink:#e8ecf2; --ink-2:#b3bccb; --muted:#8893a4;
  --rule:#29303b; --rule-strong:#4a5565;
  --accent:#3987e5; --accent-bg:#162840; --s2:#d95926; --s3:#199e70; --de:#5e6778;
  --good:#46b676; --good-bg:#15301f; --bad:#e66767; --bad-bg:#3b1b1b; --warn:#e2b84a; --warn-bg:#3a2f12;
}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{background:var(--bg);color:var(--ink);font-family:var(--sans);font-size:16px;line-height:1.7;padding:0 20px 72px;margin:0}
main{max-width:900px;margin:0 auto}
a{color:var(--accent)}
a:focus-visible,summary:focus-visible{outline:2px solid var(--accent);outline-offset:2px;border-radius:4px}
header{padding-block:48px 8px}
.eyebrow{font-family:var(--mono);font-size:12px;letter-spacing:.08em;color:var(--muted)}
h1{font-size:clamp(28px,5vw,40px);font-weight:700;line-height:1.2;letter-spacing:-.01em;margin:.3em 0 .4em;text-wrap:balance}
.lede{font-size:17px;color:var(--ink-2);max-width:42em;margin:0}
.upd{border:1.5px solid var(--accent);border-radius:8px;padding:10px 14px;margin:8px 0 16px;background:var(--panel)}
nav.toc{display:flex;flex-wrap:wrap;gap:8px;margin:22px 0 4px}
nav.toc a{font-size:13px;color:var(--ink-2);text-decoration:none;border:1px solid var(--rule-strong);border-radius:999px;padding:3px 12px;background:var(--panel)}
nav.toc a:hover{border-color:var(--accent);color:var(--accent)}
section{padding-block:34px 4px;border-top:1px solid var(--rule);margin-top:28px}
h2{font-size:26px;font-weight:700;line-height:1.25;margin:0 0 8px;text-wrap:balance}
h3{font-size:19px;font-weight:600;margin:32px 0 4px;text-wrap:balance}
p{margin:8px 0;max-width:44em}
.lead{color:var(--ink-2)}
figure{margin:18px 0 20px;background:var(--panel);border:1px solid var(--rule);border-radius:12px;padding:18px 18px 14px;min-width:0}
figcaption{font-size:14px;color:var(--ink-2);margin-top:10px;max-width:48em;line-height:1.65}
.charthead{font-size:15px;font-weight:600;margin:0 0 8px}
.scroll{overflow-x:auto;-webkit-overflow-scrolling:touch}
.scroll>svg{display:block;width:100%;min-width:640px;height:auto}
.legend{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:13px;color:var(--ink-2);margin:0 0 10px}
.legend i{display:inline-block;width:16px;height:3px;border-radius:2px;vertical-align:middle;margin-right:7px}
.legend i.sq{width:11px;height:11px;border-radius:3px}
.legend i.dash{height:0;border-top:2px dashed var(--muted);border-radius:0;background:none}
svg text{font-family:var(--sans)}
svg .ax{font-size:11.5px;fill:var(--muted)}
svg .gl{font-size:13px;fill:var(--ink)}
svg .pt{font-size:13px;font-weight:600;fill:var(--ink)}
svg .v{font-family:var(--mono);font-size:12px;fill:var(--ink);font-variant-numeric:tabular-nums}
svg .grid{stroke:var(--rule);stroke-width:1}
svg .axis{stroke:var(--rule-strong);stroke-width:1}
svg .ref{stroke:var(--muted);stroke-width:1.5;stroke-dasharray:6 4}
svg .ln{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}
svg .ln.dsh{stroke-dasharray:5 4}
svg .eb{fill:none;stroke-width:1.5}
svg .mk{stroke:var(--panel);stroke-width:2}
svg .hit{fill:transparent;cursor:default;outline:none}
svg .bg{fill:var(--panel-2);opacity:0}
svg .grp:hover .bg,svg .grp:focus-within .bg{opacity:1}
svg .xh{stroke:var(--rule-strong);stroke-width:1;opacity:0}
svg .col:hover .xh,svg .col:focus-within .xh{opacity:1}
#tip{position:fixed;z-index:10;pointer-events:none;background:var(--panel);color:var(--ink);border:1px solid var(--rule-strong);border-radius:8px;padding:8px 11px;font-size:13px;line-height:1.5;box-shadow:0 4px 14px rgba(0,0,0,.14);max-width:300px}
#tip .th{font-size:12px;color:var(--muted);margin-bottom:3px}
#tip .tr{display:flex;align-items:center;gap:8px;white-space:nowrap}
#tip .tr i{display:inline-block;width:12px;height:3px;border-radius:2px;flex:none}
#tip .tr b{font-family:var(--mono);font-weight:600}
#tip .tr span{color:var(--ink-2)}
.tbl{overflow-x:auto;margin:12px 0 6px}
table.t{border-collapse:collapse;width:100%;font-size:14px;min-width:600px}
table.t th{font-size:12.5px;font-weight:500;color:var(--muted);text-align:left;padding:6px 10px;border-bottom:1px solid var(--rule-strong);vertical-align:bottom}
table.t td{padding:8px 10px;border-bottom:1px solid var(--rule);vertical-align:top}
table.t td.num{font-family:var(--mono);font-variant-numeric:tabular-nums;white-space:nowrap}
table.t tr:last-child td{border-bottom:0}
table.t b{font-weight:700}
.iv{color:var(--muted);font-size:12px;margin-left:4px}
.vk{display:inline-flex;align-items:center;gap:6px;white-space:nowrap;font-family:var(--sans)}
.vk i{display:inline-block;width:9px;height:9px;border-radius:50%;flex:none}
.pill{display:inline-flex;align-items:center;padding:1px 10px;border-radius:999px;font-size:12.5px;font-weight:700;white-space:nowrap;font-family:var(--sans)}
.pill.ok{background:var(--good-bg);color:var(--good)}
.pill.no{background:var(--bad-bg);color:var(--bad)}
.pill.wn{background:var(--warn-bg);color:var(--warn)}
.pill.nt{background:var(--panel-2);color:var(--ink-2);font-weight:600}
.thm{background:var(--panel);border:1px solid var(--rule);border-left:4px solid var(--accent);border-radius:0 12px 12px 0;padding:12px 18px;margin:18px 0}
.thm.warn{border-left-color:var(--warn)}
.thm .lbl{font-family:var(--mono);font-size:12.5px;font-weight:700;letter-spacing:.04em;color:var(--accent);display:block;margin-bottom:2px}
.thm.warn .lbl{color:var(--warn)}
.thm p{max-width:none}
.remark{border-left:3px solid var(--rule-strong);padding:2px 16px;margin:14px 0;color:var(--ink-2);font-size:15px}
.remark b{color:var(--ink)}
.gloss{display:grid;grid-template-columns:repeat(auto-fit,minmax(270px,1fr));gap:6px 22px;margin:22px 0 4px;padding:16px 18px;background:var(--panel);border:1px solid var(--rule);border-radius:12px}
.gloss h3{grid-column:1/-1;margin:0 0 4px;font-size:16px}
.gloss div{font-size:14px;color:var(--ink-2);line-height:1.6;min-width:0}
.gloss b{color:var(--ink);margin-right:8px;font-weight:600}
ul.concl{padding-left:0;list-style:none;display:grid;gap:12px;margin:14px 0}
ul.concl li{background:var(--panel);border:1px solid var(--rule);border-radius:12px;padding:12px 16px;min-width:0}
ul.concl b{display:block;margin-bottom:2px}
ul.concl .cost{display:block;margin-top:6px;font-size:13.5px;color:var(--muted)}
ul.concl .cost b{display:inline;color:var(--ink-2);font-weight:600;margin-right:6px}
ul.plain{margin:8px 0;padding-left:1.2em;max-width:44em}
ul.plain li{margin:5px 0}
code{font-family:var(--mono);font-size:.86em;background:var(--panel-2);padding:1px 5px;border-radius:4px;overflow-wrap:anywhere}
details.data{margin-top:8px;font-size:13px}
details.data summary{cursor:pointer;color:var(--muted)}
details.data .tbl{margin-top:6px}
details.data table.t{font-size:13px}
footer{margin-top:40px;padding-top:18px;border-top:1px solid var(--rule);font-size:13px;color:var(--muted)}
footer p{max-width:none}
@media (max-width:520px){body{font-size:15.5px}h2{font-size:23px}}
"""

JS = r"""
(function(){
  var tip=document.getElementById('tip');
  function fill(el){
    var d=JSON.parse(el.getAttribute('data-tip'));
    tip.textContent='';
    var h=document.createElement('div');h.className='th';h.textContent=d.h;tip.appendChild(h);
    d.r.forEach(function(r){
      var row=document.createElement('div');row.className='tr';
      var k=document.createElement('i');k.style.background='var('+r[0]+')';
      var v=document.createElement('b');v.textContent=r[2];
      var n=document.createElement('span');n.textContent=r[1];
      row.appendChild(k);row.appendChild(v);row.appendChild(n);tip.appendChild(row);
    });
    tip.hidden=false;
  }
  function place(x,y){
    var w=tip.offsetWidth,h=tip.offsetHeight,vw=document.documentElement.clientWidth,vh=window.innerHeight;
    var l=x+14;if(l+w>vw-8)l=x-w-14;if(l<8)l=8;
    var t=y+14;if(t+h>vh-8)t=y-h-14;if(t<8)t=8;
    tip.style.left=l+'px';tip.style.top=t+'px';
  }
  document.querySelectorAll('[data-tip]').forEach(function(el){
    el.addEventListener('pointermove',function(e){fill(el);place(e.clientX,e.clientY);});
    el.addEventListener('pointerleave',function(){tip.hidden=true;});
    el.addEventListener('focus',function(){fill(el);var b=el.getBoundingClientRect();place(b.left+b.width/2,b.top+b.height/2);});
    el.addEventListener('blur',function(){tip.hidden=true;});
  });
})();
"""

SNRS = (60, 40, 30, 20)
STRIDE = (('stride_4_60', '降 4 倍 · 60 dB'), ('stride_8_60', '降 8 倍 · 60 dB'), ('stride_4_30', '降 4 倍 · 30 dB'))
DOM = dict(F='花', V='HSI-Drive')
C_REG, C_DIF, C_CLS, C_JOINT, C_SPEC = '--accent', '--s2', '--de', '--s3', '--de'


def verdict3(v):
    return {'regression': key(C_REG, '回归更好'), 'diffusion': key(C_DIF, '扩散更好'), 'tie': key(C_CLS, '打平')}[v]


def sign_verdict(p):
    """Q3's rule applied to any log-ratio entry of B+ / D."""
    return 'diffusion' if p['log'] + 2 * p['se'] < 0 else 'regression' if p['log'] - 2 * p['se'] > 0 else 'tie'


def build():
    c, ce, d = load('report__p3c_downsample_DT.json'), load('report__p3c_downsample_DT_ep100.json'), load('report__p3d_two_domains.json')
    cs, ces = c['settings'], ce['settings']
    Q1, Q2, Q3, M, X = d['Q1'], d['Q2'], d['Q3'], d['means'], d['cross']
    cc = load('report__p3d_centre_control.json')
    CD, CC, CM = cc['domains'], cc['cells'], cc['means']

    # ---- numbers used in the prose
    diffs = [-cs[k]['DT_vs_Bp']['diff'] for k, _ in STRIDE]
    wins, total = sum(cs[k]['DT_vs_Bp']['wins'] for k, _ in STRIDE), sum(cs[k]['DT_vs_Bp']['n'] for k, _ in STRIDE)
    more = [1 / cs[k]['DT_vs_Bp']['ratio'] for k, _ in STRIDE]
    rng = lambda vals: (min(vals), max(vals))
    dD = {m: rng([Q1[f'{m}_device1_{s}']['ratio'] for s in SNRS]) for m in 'FV'}
    dB = {m: rng([Q1[f'{m}_device1_{s}']['Bp']['ratio'] for s in SNRS]) for m in 'FV'}
    lin = {m: rng([M[f'M_on_{m}_device1_{s}']['L'] / M[f'{m}_on_{m}_device1_{s}']['L'] for s in SNRS]) for m in 'FV'}
    xD = rng([X[k]['D']['ratio'] for k in X])
    xB = rng([X[k]['Bp']['ratio'] for k in X])
    xcov = rng([M[f'F_on_V_{k.split("_", 1)[1]}']['Bp_cov90'] for k in X])
    zs = rng([cs[k]['means']['D'] for k, _ in STRIDE])
    p0 = lambda r: f'{abs(r - 1) * 100:.0f}'
    v60 = Q3['V_device1_60']['ratio']
    bmax = max(((Q1[f'{m}_device1_{s}']['Bp']['ratio'], m, s) for m in 'FV' for s in SNRS), key=lambda t: abs(t[0] - 1))
    # centre control (spec section 8)
    sh = {m: CD[m]['share'] for m in 'FV'}
    cmax = {m: max(CC[f'{m}_device1_{s}']['C']['ratio'] for s in SNRS) for m in 'FV'}
    crng = {m: rng([CC[f'{m}_device1_{s}']['C']['ratio'] for s in SNRS]) for m in 'FV'}
    vtxt = dict(centre='主要是先验', mixing='主要是数据混合', both='两者都有')
    # how much better the control would have to be, uniformly, for the interval's lower end / the point share to reach 0.5
    shift = {m: ((math.exp((sh[m]['lo'] - 0.5) * CD[m]['T']['log']) - 1) * 100, (math.exp((sh[m]['share'] - 0.5) * CD[m]['T']['log']) - 1) * 100)
             for m in 'FV'}
    # post hoc: Q2 if the joint regressor lost only the mixing part (prior's own joint loss minus X, four device-1 SNRs)
    prior_part = {m: sum(Q1[f'{m}_device1_{s}']['Bp']['log'] for s in SNRS) / 4 for m in 'FV'}
    q2x = {m: math.exp(prior_part[m] - CD[m]['X']['log']) for m in 'FV'}
    v60c = CC['V_device1_60']['C']
    c4020 = (CC['F_device1_40']['C']['log'], CC['F_device1_20']['C']['log'])
    # hand-typed context, not in the four reports (sources in the footer and in the 3d results note, section 9)
    SEED = dict(ep17_50=1.6, ep100_50=0.4, ep17_200=0.5)   # %: B-track d = 4 regressor, seed 43 vs 42, mean per-cube log ratio
    sigB = {m: [s for s in SNRS if abs(Q1[f'{m}_device1_{s}']['Bp']['log']) > 2 * Q1[f'{m}_device1_{s}']['Bp']['se']] for m in 'FV'}
    worseB = {m: [s for s in sigB[m] if Q1[f'{m}_device1_{s}']['Bp']['log'] > 0] for m in 'FV'}

    # ---- Phase 3e (mixture prior) and the seed repeat
    E3, sr, dg = load('report__p3e_mixture_prior.json'), load('report__p3s_seed_repeat.json'), load('diag__p3e_monitoring.json')
    EC, ED, EM = E3['cells'], E3['domains'], E3['means']
    S1, SG, S2, ST = sr['S1'], sr['S1_sigma_seed'], sr['S2'], sr['S3']['two_seeds']
    avg = lambda cells, m, f=lambda c: c['log']: sum(f(cells[f'{m}_device1_{s}']) for s in SNRS) / 4

    def rec_ratio(a, b):
        # per-cube log(RMSE_a / RMSE_b) of two eval records, paired by file name
        A, B = (load(os.path.join('eval', n + '.json')) for n in (a, b))
        ra, rb = dict(zip(A['files'], A['per_cube']['D']['rmse_pct'])), dict(zip(B['files'], B['per_cube']['D']['rmse_pct']))
        files = sorted(ra)
        assert set(files) == set(rb)
        return files, [math.log(ra[f] / rb[f]) for f in files]

    def entry(files, d):
        mu = sum(d) / len(d)
        return dict(log=mu, se=cluster_se(d, files)[0], ratio=math.exp(mu))

    xm = {}   # D_X / D_M at matched seeds: xm[(m, seed)] = ([entry per cell incl. device 2], SNR-averaged entry)
    for m in 'FV':
        for seed, xn, mn in ((42, 'p3e_X_on_{m}_{c}_main', 'p3d_M_on_{m}_{c}_main'), (43, 'p3s_X_on_{m}_{c}_main', 'p3s_M_on_{m}_{c}_main')):
            cells_, acc = [], None
            for cl in [f'device1_{s}' for s in SNRS] + ['device2_30']:
                ff, dd = rec_ratio(xn.format(m=m, c=cl), mn.format(m=m, c=cl))
                cells_.append(entry(ff, dd))
                if cl != 'device2_30':
                    acc = dd if acc is None else [x + y for x, y in zip(acc, dd)]
            xm[(m, seed)] = (cells_, entry(ff, [x / 4 for x in acc]))
    # the yardstick of the seed-repeat spec (section 5), applied post hoc to the two-seed values
    yard = {}
    for m in 'FV':
        sig = SG[m]
        qx1 = avg(ST['QX1'], m)
        yard[m] = dict(T=S2[m]['T']['log'] / sig, X1=qx1 / sig, X1r=math.exp(qx1), XM=(xm[(m, 42)][1]['log'] + xm[(m, 43)][1]['log']) / 2 / sig,
                       Q2=abs(ST['Q2'][m]['log']) / math.hypot(ST['Q2'][m]['se'], sig), QX2=abs(ST['QX2'][m]['log']) / math.hypot(ST['QX2'][m]['se'], sig))
    rem2 = {m: avg(ST['QX1'], m) / S2[m]['T']['log'] for m in 'FV'}     # remaining share on two seeds (post hoc)
    s1max = max(abs(v['device1_mean']['log']) for v in S1.values())
    s1min = min(abs(v['device1_mean']['log']) for v in S1.values())
    dfm = sr['S1_D_F_machine']
    yes_no = dict(no='否', yes='是', undecided='未定')

    # ---- 3c
    series_a = [('DT', '回归器（为该设置训练）', C_REG), ('Bp', 'B⁺（扩散，不重训）', C_DIF), ('L_interp_plain', '插值 + 线性', C_CLS)]
    chart_a = bar_chart([(lab, cs[k]['means']) for k, lab in STRIDE], series_a, 6, range(0, 7), 'RMSE（占量程的 %），越低越好')
    rows_a, rows_e = [], []
    for k, lab in STRIDE:
        s, e = cs[k], ces[k]
        p, q = s['DT_vs_Bp'], s['DT_vs_interp']
        rows_a.append([lab, f'<b>{num(s["means"]["DT"])}</b> <span class="iv">第 {s["DT_checkpoint"]["epoch"]} 轮</span>', num(s['means']['Bp']),
                       num(s['means']['L_interp_plain']), num(s['means']['D']), f'{signed(p["diff"])} ± {num(p["se"])}',
                       f'{p["wins"]} / {p["n"]}', verdict3(s['better'])])
        p, q = e['DT_vs_Bp'], e['DT_vs_interp']
        rows_e.append([lab, num(e['means']['DT']), f'{signed(p["diff"])} ± {num(p["se"])}', verdict3(e['better']),
                       f'{signed(q["diff"])} ± {num(q["se"])}'])
    tab_a = table(['设置', '回归器 DT', 'B⁺', '插值 + 线性', '没见过缺失像素的回归器', 'DT − B⁺ ± SE', 'DT 获胜的 cube', '判定'],
                  rows_a, numcols=(1, 2, 3, 4, 5, 6))
    tab_e = table(['设置', '回归器 DT，第 100 轮', 'DT − B⁺ ± SE', '判定', 'DT − 插值 ± SE'], rows_e, numcols=(1, 2, 4))
    e8 = ces['stride_8_60']['DT_vs_interp']

    # ---- 3d
    ser_b = [('D', '回归器 D', C_REG, False), ('Bp', '扩散 B⁺', C_DIF, False)]
    panels_b = [(f'{DOM[m]}（50 个测试{" cube" if m == "F" else "块"}）',
                 dict(D=[Q1[f'{m}_device1_{s}'] for s in SNRS], Bp=[Q1[f'{m}_device1_{s}']['Bp'] for s in SNRS])) for m in 'FV']
    chart_b = ratio_chart(panels_b, ser_b, 0.9, 1.6, (1.0, 1.2, 1.4, 1.6), '1.00 无损失', 'below', SNRS, '信噪比（dB），越往右噪声越大',
                          '联合训练的模型相对单独训练的模型的误差比，按信噪比')
    ser_c = [('spec', '单独训练的一对', C_SPEC, True), ('joint', '联合训练的一对', C_JOINT, False)]
    panels_c = [(f'{DOM[m]}（50 个测试{" cube" if m == "F" else "块"}）',
                 dict(spec=[Q3[f'{m}_device1_{s}']['specialist'] for s in SNRS], joint=[Q3[f'{m}_device1_{s}'] for s in SNRS])) for m in 'FV']
    chart_c = ratio_chart(panels_c, ser_c, 0.5, 1.4, (0.6, 0.8, 1.0, 1.2, 1.4), '1.00 相同', 'above', SNRS, '信噪比（dB），越往右噪声越大',
                          'B⁺ 误差除以回归器误差，单独训练和联合训练各一条线')
    cells = [(m, dev, s) for m in 'FV' for dev, s in [('device1', x) for x in SNRS] + [('device2', 30)]]
    setting = lambda dev, s: f'{s} dB' if dev == 'device1' else f'设备 2 · {s} dB'
    q1v = {'yes': '<span class="pill nt">是</span>', 'no': '<span class="pill nt">否</span>', 'undecided': '<span class="pill nt">未定</span>',
           'reported only': '<span class="iv">仅报告</span>'}
    rows_q1 = [[DOM[m], setting(dev, s), ratio_cell(Q1[f'{m}_{dev}_{s}']), q1v[Q1[f'{m}_{dev}_{s}']['verdict']], ratio_cell(Q1[f'{m}_{dev}_{s}']['Bp'])]
               for m, dev, s in cells]
    tab_q1 = table(['测试数据', '设置', '回归器：联合 ÷ 单独 <span class="iv">±2 SE 区间</span>', '一个回归器够用吗', 'B⁺：联合 ÷ 单独 <span class="iv">±2 SE 区间</span>'],
                   rows_q1, numcols=(2, 4))
    rows_q3 = [[DOM[m], setting(dev, s), ratio_cell(Q3[f'{m}_{dev}_{s}']['specialist']), verdict3(sign_verdict(Q3[f'{m}_{dev}_{s}']['specialist'])),
                ratio_cell(Q3[f'{m}_{dev}_{s}']), verdict3(Q3[f'{m}_{dev}_{s}']['verdict'])] for m, dev, s in cells]
    tab_q3 = table(['测试数据', '设置', '单独训练：B⁺ ÷ D <span class="iv">±2 SE 区间</span>', '单独训练时', '联合训练：B⁺ ÷ D <span class="iv">±2 SE 区间</span>', '联合训练时'], rows_q3, numcols=(2, 4))
    rows_all = []
    for m, dev, s in cells:
        a, b = M[f'{m}_on_{m}_{dev}_{s}'], M[f'M_on_{m}_{dev}_{s}']
        rows_all.append([DOM[m], setting(dev, s), num(a['L']), num(a['D']), num(a['Bp']), num(a['Bp_cov90'], 2),
                         num(b['L']), num(b['D']), num(b['Bp']), num(b['Bp_cov90'], 2)])
    tab_all = table(['测试数据', '设置', '单独：线性 L', '单独：回归器 D', '单独：B⁺', '单独：B⁺ 90 % 覆盖', '联合：线性 L', '联合：回归器 D', '联合：B⁺',
                     '联合：B⁺ 90 % 覆盖'], rows_all, numcols=tuple(range(2, 10)))
    rows_q2, parts_b = [], []
    for m in 'FV':
        p = Q2[m]
        partD = sum(Q1[f'{m}_device1_{s}']['log'] for s in SNRS) / 4
        partB = sum(Q1[f'{m}_device1_{s}']['Bp']['log'] for s in SNRS) / 4
        parts_b.append(math.exp(partB))
        rows_q2.append([DOM[m], f'{num(p["ratio"])} <span class="iv">{num(band(p)[0], 2)}–{num(band(p)[1], 2)}</span>', pct(p['ratio']),
                        pct(math.exp(partD)), pct(math.exp(partB))])
    tab_q2 = table(['测试数据', 'B⁺ ÷ D 的变化 <span class="iv">±2 SE 区间</span>', '即', '其中回归器误差变化', '其中 B⁺ 误差变化'], rows_q2,
                   numcols=(1, 2, 3, 4))
    rows_x = []
    for k in X:
        dev, s = k.split('_')[1], k.split('_')[2]
        a = M[f'F_on_V_{dev}_{s}']
        rows_x.append([setting(dev, s), num(a['L']), num(a['D']), num(a['Bp']), num(X[k]['D']['ratio'], 2) + ' 倍', num(X[k]['Bp']['ratio'], 2) + ' 倍',
                       num(a['Bp_cov90'], 2)])
    tab_x = table(['设置', '线性 L', '回归器 D', 'B⁺', 'D：相对 HSI-Drive 专门模型', 'B⁺：相对 HSI-Drive 专门模型', 'B⁺ 的 90 % 区间覆盖率'], rows_x,
                  numcols=tuple(range(1, 7)))

    def data_table(panels, series):
        rows = []
        for title, data in panels:
            for i, s in enumerate(SNRS):
                rows.append([title.split('（')[0], f'{s} dB'] + [ratio_cell(data[k][i]) for k, *_ in series])
        return table(['测试数据', '设置'] + [n for _, n, *_ in series], rows, numcols=tuple(range(2, 2 + len(series))))

    ser_d = [('C', '对照：只用一个数据集，合并先验', C_JOINT, True), ('T', '联合训练', C_REG, False)]
    panels_d = [(f'{DOM[m]}（50 个测试{" cube" if m == "F" else "块"}）',
                 dict(C=[CC[f'{m}_device1_{s}']['C'] for s in SNRS], T=[CC[f'{m}_device1_{s}']['T'] for s in SNRS])) for m in 'FV']
    chart_d = ratio_chart(panels_d, ser_d, 0.9, 1.6, (1.0, 1.2, 1.4, 1.6), '1.00 单独训练', 'below', SNRS, '信噪比（dB），越往右噪声越大',
                          '对照回归器和联合回归器的误差各除以单独训练的回归器，按信噪比')
    rows_sh = []
    for m in 'FV':
        r = CD[m]
        rows_sh.append([DOM[m], num(r['T']['ratio']), num(r['C']['ratio']), num(r['X']['ratio']),
                        f'{num(r["share"]["share"], 2)} <span class="iv">{num(r["share"]["lo"])}–{num(r["share"]["hi"])}</span>',
                        f'<span class="pill nt">{vtxt[r["verdict"]]}</span>'])
    tab_sh = table(['测试数据', '总损失：联合 ÷ 单独', '先验部分：对照 ÷ 单独', '混合部分：联合 ÷ 对照', '先验部分所占比例 <span class="iv">95 % 区间</span>', '判定'],
                   rows_sh, numcols=(1, 2, 3, 4))
    rows_cc = []
    for m, dev, s in cells:
        k = f'{m}_{dev}_{s}'
        rows_cc.append([DOM[m], setting(dev, s), num(CM[k]['D_specialist']), num(CM[k]['D_control']), num(CM[k]['D_joint']),
                        ratio_cell(CC[k]['C']), ratio_cell(CC[k]['X'])])
    tab_cc = table(['测试数据', '设置', '单独训练 D', '对照 D', '联合 D', '先验部分 <span class="iv">±2 SE 区间</span>', '混合部分 <span class="iv">±2 SE 区间</span>'],
                   rows_cc, numcols=(2, 3, 4, 5, 6))

    # ---- 3e
    ser_e = [('M', '联合回归器 D_M（合并先验）', C_JOINT, False), ('X', '联合回归器 D_X（混合先验）', C_REG, False),
             ('Bp', '联合扩散先验 B⁺_M', C_DIF, True)]
    panels_e = [(f'{DOM[m]}（50 个测试{" cube" if m == "F" else "块"}）',
                 dict(M=[Q1[f'{m}_device1_{s}'] for s in SNRS], X=[EC[f'{m}_device1_{s}']['QX1'] for s in SNRS],
                      Bp=[Q1[f'{m}_device1_{s}']['Bp'] for s in SNRS])) for m in 'FV']
    chart_e = ratio_chart(panels_e, ser_e, 0.9, 1.6, (1.0, 1.2, 1.4, 1.6), '1.00 单独训练', 'below', SNRS, '信噪比（dB），越往右噪声越大',
                          '两个联合回归器和联合扩散先验的误差各除以单独训练的模型，按信噪比')
    rows_e3 = []
    for m, dev, s in cells:
        k = f'{m}_{dev}_{s}'
        ec = EC[k]
        q1 = q1v[ec['QX1']['verdict']]
        rows_e3.append([DOM[m], setting(dev, s), num(EM[k]['D_spec']), num(EM[k]['D_joint']), num(EM[k]['D_mix']), ratio_cell(ec['QX1']) + ' ' + q1,
                        ratio_cell(ec['gain_over_joint']), ratio_cell(ec['QX3']) + ' ' + verdict3(ec['QX3']['verdict']), num(ec['QX3']['joint_3d']['ratio'])])
    tab_e3 = table(['测试数据', '设置', '单独 D', '联合 D_M', '联合 D_X', 'D_X ÷ 单独 <span class="iv">±2 SE 区间</span>', 'D_X ÷ D_M <span class="iv">±2 SE 区间</span>',
                    'B⁺_M ÷ D_X <span class="iv">±2 SE 区间</span>', 'B⁺_M ÷ D_M（3d）'], rows_e3, numcols=(2, 3, 4, 5, 6, 7, 8))
    rows_qx2 = []
    for m in 'FV':
        a, b, d3 = ED[m]['QX2'], ST['QX2'][m], Q2[m]
        rows_qx2.append([DOM[m], f'{num(a["ratio"])} <span class="iv">{num(band(a)[0], 2)}–{num(band(a)[1], 2)}</span>', pct(a['ratio']),
                         f'{num(b["ratio"])} <span class="iv">{num(band(b)[0], 2)}–{num(band(b)[1], 2)}</span>', pct(b['ratio']),
                         num(yard[m]['QX2'], 1), pct(d3['ratio'])])
    tab_qx2 = table(['测试数据', '种子 42：B⁺ ÷ D 的变化 <span class="iv">±2 SE 区间</span>', '即', '两个种子 <span class="iv">±2 SE 区间</span>', '即',
                     '加上种子波动后离 0 几个标准差', 'Phase 3d（D_M，种子 42）'], rows_qx2, numcols=(1, 2, 3, 4, 5, 6))
    rows_xm = []
    for m in 'FV':
        for seed in (42, 43):
            cs_, me = xm[(m, seed)]
            rows_xm.append([DOM[m], f'种子 {seed}'] + [num(c['ratio']) for c in cs_] + [ratio_cell(me)])
    tab_xm = table(['测试数据', '两个网络的种子', '60 dB', '40 dB', '30 dB', '20 dB', '设备 2', '设备 1 平均 <span class="iv">±2 SE 区间</span>'], rows_xm,
                   numcols=(2, 3, 4, 5, 6, 7))
    GD = dg['groups']
    glab = dict(sequential='顺序', snapshot='快照', right='判对', wrong='判错')
    rows_dg = []
    for k, g in GD.items():
        dm, mode, w = k.split('_')
        rows_dg.append([DOM[dm], glab[mode], glab[w], str(g['n']), num(math.exp(g['log_X_spec'])), num(math.exp(g['log_M_spec']))])
    tab_dg = table(['数据集', '测量模式', '数据集归属', '样本数', 'D_X ÷ 单独', 'D_M ÷ 单独'], rows_dg, numcols=(3, 4, 5))
    wrongF = E3['weights']['F_device1_20']

    # ---- seed repeat
    NET = [('F_on_F', 'D_F（花，单独训练）'), ('PF_on_F', 'D_F|P（花，合并先验）'), ('M_on_F', 'D_M（联合，合并先验）· 花'), ('X_on_F', 'D_X（联合，混合先验）· 花'),
           ('V_on_V', 'D_V（HSI-Drive，单独训练）'), ('PV_on_V', 'D_V|P（HSI-Drive，合并先验）'), ('M_on_V', 'D_M · HSI-Drive'), ('X_on_V', 'D_X · HSI-Drive')]
    rows_s1 = [[lab] + [num(S1[k]['cells'][f'device1_{s}']['ratio']) for s in SNRS] + [num(S1[k]['cells']['device2_30']['ratio']), ratio_cell(S1[k]['device1_mean'])]
               for k, lab in NET]
    tab_s1 = table(['网络', '60 dB', '40 dB', '30 dB', '20 dB', '设备 2', '设备 1 平均 <span class="iv">±2 SE 区间</span>'], rows_s1, numcols=(1, 2, 3, 4, 5, 6))
    S42 = sr['S3']['seed_42']
    rows_s3 = []
    for lab, q, m in [('一个回归器够用吗（合并先验，Phase 3d）', 'Q1', None), ('一个回归器够用吗（混合先验，Phase 3e）', 'QX1', None)]:
        rows_s3.append([lab, '两个数据集', yes_no[S42[q + '_answer']], yes_no[ST[q + '_answer']]])
    for lab, q in [('数据变宽后 B⁺ ÷ D 的变化（合并先验）', 'Q2'), ('数据变宽后 B⁺ ÷ D 的变化（混合先验）', 'QX2')]:
        for m in 'FV':
            a, b = S42[q][m], ST[q][m]
            rows_s3.append([lab, DOM[m], f'{pct(a["ratio"])} <span class="iv">{signed(a["log"])} ± {num(a["se"])}</span>',
                            f'{pct(b["ratio"])} <span class="iv">{signed(b["log"])} ± {num(b["se"])}</span>'])
    tab_s3 = table(['问题', '数据集', '种子 42（已判定）', '两个种子平均'], rows_s3, numcols=(2, 3))
    rows_yd = []
    for lab, k, fmt in [('联合回归器 D_M ÷ 单独（四个信噪比平均）', 'T', None), ('联合回归器 D_X ÷ 单独', 'X1', None), ('D_X ÷ D_M', 'XM', None),
                        ('B⁺ ÷ D 的变化（合并先验）', 'Q2', None), ('B⁺ ÷ D 的变化（混合先验）', 'QX2', None)]:
        rows_yd.append([lab] + [num(abs(yard[m][k]), 1) for m in 'FV'])
    tab_yd = table(['两个种子平均后的差别', '花：几个种子标准差', 'HSI-Drive：几个种子标准差'], rows_yd, numcols=(1, 2))
    rows_s2 = []
    for m in 'FV':
        r = S2[m]
        cmb = r['seed_combinations'].values()
        rows_s2.append([DOM[m], num(r['T']['ratio']), num(r['C']['ratio']), num(r['X']['ratio']), num(r['share']['share'], 2),
                        f'{num(r["share_bootstrap"]["lo"], 2)}–{num(r["share_bootstrap"]["hi"], 2)}',
                        f'{num(min(cmb), 2)} 到 {num(max(cmb), 2)}', '<span class="pill nt">分不出</span>'])
    tab_s2 = table(['测试数据', '总损失：联合 ÷ 单独', '先验部分', '混合部分', '先验部分所占比例', '只算测试数据抽样的 95 % 区间', '8 种单种子组合',
                    '哪部分更大'], rows_s2, numcols=(1, 2, 3, 4, 5))

    hit, miss, part = '<span class="pill ok">命中</span>', '<span class="pill no">落空</span>', '<span class="pill wn">部分命中</span>'
    in_rng = lambda k: hit if cs[k]['in_predicted_range'] else miss
    f40 = Q3['F_device1_40']['ratio']
    rows_p = [
        ['降 4 倍 · 60 dB：DT 在 2.0–2.4 %，比 B⁺ 和插值都好', f'{num(cs["stride_4_60"]["means"]["DT"])} %，两项都成立', in_rng('stride_4_60')],
        ['降 8 倍 · 60 dB：DT 在 4.2–4.6 %，比 B⁺ 和插值都好', f'{num(cs["stride_8_60"]["means"]["DT"])} %，两项都成立', in_rng('stride_8_60')],
        ['降 4 倍 · 30 dB：DT 在 2.9–3.7 %，比 B⁺ 和插值都好', f'{num(cs["stride_4_30"]["means"]["DT"])} %，比预测的范围更低；两项比较成立',
         part if not cs['stride_4_30']['in_predicted_range'] else hit],
        ['一个回归器够用：联合 ÷ 单独在花上 1.00–1.05，在 HSI-Drive 上 0.95–1.05',
         f'花 {num(dD["F"][0], 2)}–{num(dD["F"][1], 2)}，HSI-Drive {num(dD["V"][0], 2)}–{num(dD["V"][1], 2)}', miss],
        ['数据变宽不改变 B⁺ 与 D 的相对位置（变化不超过 5 %）', f'花 {pct(Q2["F"]["ratio"])}，HSI-Drive {pct(Q2["V"]["ratio"])}', miss],
        ['联合模型在花上：60 和 40 dB 两者相差 5 % 以内，30 和 20 dB 及设备 2 上 B⁺ 更好',
         f'60、30、20 dB 和设备 2 成立；40 dB 时 B⁺ 好 {p0(f40)} %', part],
        ['联合模型在 HSI-Drive 上：次序和花上一样', f'随噪声增大 B⁺ 变好，这一点相同；但 60 dB 回归器好 {p0(v60)} %，40 dB 打平', part],
        ['花上训练的模型用到 HSI-Drive，30 和 20 dB 的误差至少是专门模型的 1.5 倍，B⁺ 和 D 都是',
         f'{num(min(X["V_device1_30"]["D"]["ratio"], X["V_device1_20"]["D"]["ratio"], X["V_device1_30"]["Bp"]["ratio"], X["V_device1_20"]["Bp"]["ratio"]), 1)}–'
         f'{num(max(X["V_device1_30"]["D"]["ratio"], X["V_device1_20"]["D"]["ratio"], X["V_device1_30"]["Bp"]["ratio"], X["V_device1_20"]["Bp"]["ratio"]), 1)} 倍', hit],
        ['对照实验：联合回归器的损失主要来自数据混合（先验部分占不到一半），并且在设备 1 的每个信噪比上，对照 ÷ 单独在花上不超过 1.10、在 HSI-Drive 上不超过 1.15',
         f'先验部分占 {num(sh["F"]["share"], 2)}（花）和 {num(sh["V"]["share"], 2)}（HSI-Drive）；对照 ÷ 单独最高 {num(cmax["F"], 2)}（花 40 dB）和 {num(cmax["V"], 2)}（HSI-Drive 20 dB）',
         hit if all(CD[m]['prediction_1']['share_below_half'] and CD[m]['prediction_1']['ratio_within_bound'] for m in 'FV') else miss],
        ['对照实验：两个数据集上，先验部分都在 20 dB 最大',
         f'HSI-Drive 是。花上 40 dB 和 20 dB 几乎一样（{num(c4020[0])} 对 {num(c4020[1])}，对数尺度，相差远小于标准误），形式上不成立',
         part],
        ['混合先验回归器：四个信噪比平均，D_X ÷ 单独在花上不超过 1.05、在 HSI-Drive 上不超过 1.08',
         f'花 {num(ED["F"]["QX1"]["ratio"])}，HSI-Drive {num(ED["V"]["QX1"]["ratio"])}（种子 42；两个种子 {num(yard["F"]["X1r"])} 和 {num(yard["V"]["X1r"])}）', miss],
        ['混合先验回归器：“一个回归器够用吗”判为未定（没有格子判“否”）',
         f'{sum(EC[f"{m}_device1_{s}"]["QX1"]["verdict"] == "no" for m in "FV" for s in SNRS)} 个格子判“否”，答案是否', miss],
        ['混合先验回归器：数据变宽对扩散的影响变成“没有可检测的变化”', '两个数据集仍是扩散得益', miss],
        ['混合先验回归器：作为同一个模型，设备 1 八个格子的判定（花 60、40 dB 打平或回归更好，30、20 dB 扩散更好；HSI-Drive 60、40、30 dB 打平或回归更好，20 dB 扩散更好）',
         '花 40 dB 不对（扩散更好），其余七个对', miss],
        ['种子重复：同一网络换种子，四个信噪比平均差别不超过 2 %，种子标准差不超过 0.01',
         f'最大 {p0(math.exp(s1max))} %（D_F），不含 D_F 也有 {p0(math.exp(sr["prediction_1"]["without_D_F"]["max_abs_d"]))} %；种子标准差 {num(SG["pooled"])}', miss],
        ['种子重复：两个种子平均后，先验部分比例在 0.45–0.65 之间，且至少一个数据集上分不出哪部分更大',
         f'花 {num(S2["F"]["share"]["share"], 2)}，超出范围；两个数据集都分不出（这半句成立）', miss],
        ['种子重复：混合先验回归器的两个判定在两个种子上不变', '不变', hit if sr['prediction_3']['held'] else miss],
    ]
    tab_p = table(['实验前写下的预测', '实际', ''], rows_p)

    body = f"""
<header>
<div class="eyebrow">DIFFU_HSI · PHASE 3c / 3d / 3e · 2026-12-19</div>
<h1>降采样和双数据集下，回归与扩散谁更好</h1>
<p class="lede">三组实验的结果。第一组：带噪声的空间降采样下，为该设置专门训练的回归器和扩散谁更准。第二组：把花数据集和 HSI-Drive 合在一起训练一个模型时，回归器还够不够用，以及一个区分原因的对照实验。第三组：用两个数据集各自的先验组成的混合先验做联合回归器的起点；再把所有回归器换一个随机种子各重训一次，看结论稳不稳。</p>
<nav class="toc"><a href="#concl">结论</a><a href="#stride">带噪声的降采样</a><a href="#two">花 + HSI-Drive</a><a href="#control">对照实验</a><a href="#mix">混合先验回归器</a><a href="#seed">种子重复</a><a href="#pred">预测对照</a><a href="#limits">局限</a></nav>
</header>

<section id="concl">
<h2>结论</h2>
<p class="upd"><b>12-20 更新：花上的判定已被推翻。</b>后来每个花上用到的回归器各训练了 6 个种子（<code>docs/superpowers/plans/2026-12-19-flower-seeds-RESULTS.md</code>）。花上，联合回归器不再能确定比单独训练的差（1.01 倍，区间 0.90–1.14），“数据变宽对扩散有利”变成“检测不到变化”。下面关于花的这两类说法只代表种子 42（花的单独回归器那一次是同配方 7 次训练里最好的）。HSI-Drive 的说法不受影响。给外行看的结论页：<a href="https://claude.ai/artifact/Unj9dXC6JuJGDtfZAYZFN4">扩散与回归：结论报告</a>。</p>
<ul class="concl">
<li><b>带噪声的降采样：回归更好，三个设置全部如此。</b>专门训练的回归器比 B⁺ 低 {num(min(diffs), 2)}–{num(max(diffs), 2)} 个百分点，{total} 次逐 cube 比较赢了 {wins} 次。
<span class="cost"><b>条件</b>回归器每个设置要单独训练约 5.7 小时，而且事先知道降采样倍数和噪声大小。B⁺ 是同一个模型，不重训。</span></li>
<li><b>一个回归器管两个数据集：比各自单独训练的差。</b>误差在花上高 {p0(dD['F'][0])}–{p0(dD['F'][1])} %，在 HSI-Drive 上高 {p0(dD['V'][0])}–{p0(dD['V'][1])} %（设备 1 的四个信噪比；没训练过的设备 2 上，HSI-Drive 高 {p0(Q1['V_device2_30']['ratio'])} %），噪声大的时候差得更多。实验前登记的问题是一个回归器能否同时胜任，答案是否。
<span class="cost"><b>种子</b>换一个随机种子重训后答案不变。HSI-Drive 上的差距超出回归器自己的种子波动；花上平均差距在边界上，只有 40 dB 那一格明确超出（见<a href="#seed">种子重复</a>）。</span></li>
<li><b>同时训练的扩散先验损失小得多。</b>四个信噪比平均，B⁺ 的误差只高 {p0(math.exp(prior_part['F']))} %（花）和 {p0(math.exp(prior_part['V']))} %（HSI-Drive）。HSI-Drive 上各信噪比 {pct(dB['V'][0])} 到 {pct(dB['V'][1])}，都在误差范围以内；花上 {pct(dB['F'][0])} 到 {pct(dB['F'][1])}，其中 {'、'.join(str(q) for q in worseB['F'])} dB 明显变差，60 dB 时比回归器（{pct(Q1['F_device1_60']['ratio'])}）损失还多。</li>
<li><b>所以对这个回归器而言，数据变宽以后扩散占优的范围变大。</b>花上从 40 dB 起扩散更好，单独训练时是从 30 dB 起。HSI-Drive 上从 30 dB 起，单独训练时只有 20 dB。60 dB 时回归仍不输：花上打平，HSI-Drive 上回归好 {p0(v60)} %。
<span class="cost"><b>注意</b>这个变化全部来自回归器变差，扩散并没有变好。</span>
<span class="cost"><b>种子</b>两个种子平均后，B⁺ ÷ D 在花上变化 {pct(ST['Q2']['F']['ratio'])}，在 HSI-Drive 上 {pct(ST['Q2']['V']['ratio'])}，仍是扩散得益。算上回归器的种子波动，HSI-Drive 的变化站得住，花上的不行。</span></li>
<li><b>回归器变差的原因：合并高斯先验和数据混合各占约一半。</b>只用一个数据集、但换成合并高斯先验的对照回归器，已经比单独训练的差 {p0(CD['F']['C']['ratio'])} %（花）和 {p0(CD['V']['C']['ratio'])} %（HSI-Drive）；联合回归器在此基础上又差 {p0(CD['F']['X']['ratio'])} % 和 {p0(CD['V']['X']['ratio'])} %。两部分都明显大于零。先验部分占总损失的 {num(sh['F']['share'], 2)} 和 {num(sh['V']['share'], 2)}。实验前定的判定看的是这个比例的 95 % 区间下限，它只比 0.5 高 {num(sh['F']['lo'] - 0.5)} 和 {num(sh['V']['lo'] - 0.5)}，所以按规则判为“主要是先验”；但换一个随机种子重新训练，判定就可能变成“两者都有”，所以说不出哪一部分更大。
<span class="cost"><b>两个种子</b>换种子重训后仍然分不出哪部分更大，按实验前的规定读作“两者都有，大约各一半”。事后看 8 种单种子组合：HSI-Drive 上两部分都明显大于零，先验部分约占 {num(S2['V']['share']['share'], 2)}；花上两个种子连两部分的正负都定不了。</span></li>
<li><b>改用混合先验做起点，联合回归器仍然比单独训练的差，数据变宽仍然对扩散有利。</b>新的联合回归器 D_X 的起点和尺度图来自两个数据集各自的高斯先验组成的混合，每个 cube 按读数算权重。测试时它几乎总能认出 cube 来自哪个数据集，起点和单独训练的模型逐位相同。即便如此，四个信噪比平均，它在花上仍差 {p0(ED['F']['QX1']['ratio'])} %，在 HSI-Drive 上差 {p0(ED['V']['QX1']['ratio'])} %（种子 42；两个种子平均 {p0(yard['F']['X1r'])} % 和 {p0(yard['V']['X1r'])} %）。在 HSI-Drive 上，更好的起点有用：比合并先验的联合回归器好 {p0(xm[('V', 42)][1]['ratio'])} %，补回一半到六成损失（种子 42 为 {p0(2 - ED['V']['remaining_share']['share'])} %，两个种子平均约一半，后者是事后计算）。在花上没用。
<span class="cost"><b>种子</b>两个种子下判定都不变。但“数据变宽对扩散有利”只在 HSI-Drive 上超出种子波动，而且只是勉强超出：在那里它成立，不只是合并先验造成的。在花上只是同方向的迹象。</span></li>
<li><b>回归器的种子波动比我预想的大一个数量级。</b>同一个网络换一个随机种子，在同样 50 个测试 cube 上差 {p0(math.exp(s1min))}–{p0(math.exp(s1max))} %（四个信噪比平均，预测不超过 2 %）。花的单独训练模型 D_F 原来那一次是同一配方三次训练里最好的。实验前定的标准是：差别在两倍种子标准差以内，不算设计带来的效应。按这个标准（事后计算），HSI-Drive 上回归器之间的差别都在波动以外。花上，数据变宽后 B⁺ ÷ D 的变化不论怎么算都在波动以内；联合回归器的损失在边界上，只有个别格子（如 40 dB）明确超出。</li>
<li><b>遇到没见过的数据集，两类模型都失效。</b>只在花上训练的模型用到 HSI-Drive 上，误差是专门模型的 {num(min(xD[0], xB[0]), 1)}–{num(max(xD[1], xB[1]), 1)} 倍，扩散和回归一样。B⁺ 的 90 % 区间只覆盖 {xcov[0] * 100:.0f}–{xcov[1] * 100:.0f} % 的真值。扩散不用重训这一点，对传感器变化成立，对场景变化不成立。</li>
<li><b>我的三条主要预测都落空了。</b>我预测联合回归器的损失不超过 5 %，实际最多 {p0(dD['V'][1])} %。我预测数据变宽不会改变两者的相对位置，实际 B⁺ 相对回归器的误差比降了 {p0(Q2['F']['ratio'])} % 和 {p0(Q2['V']['ratio'])} %。对照实验前我预测损失主要来自数据混合，实际合并先验单独就造成了一半左右。混合先验回归器的四条预测也全部落空，种子重复的三条预测落空两条。</li>
</ul>
<div class="gloss">
<h3>用到的术语</h3>
<div><b>RMSE</b>均方根误差，写成 [0, 1] 量程的百分比，越低越好。</div>
<div><b>dB</b>信噪比。60 dB 接近无噪声，20 dB 噪声很强。</div>
<div><b>回归器 D</b>一次前向直接输出光谱的网络。它的输入是线性估计，输出是对线性估计的修正。</div>
<div><b>B⁺</b>无条件扩散先验，采样时用已知的测量算子引导，最后一步做高斯后验抽样。取 32 次抽样的平均。</div>
<div><b>线性 L</b>高斯先验下的线性最小均方估计。它是回归器的起点：回归器的输入是它，学的是对它的修正。</div>
<div><b>尺度图</b>同一个高斯先验给出的后验标准差。顺序模式下它在每个信噪比、每个波段是一个常数，与像素无关。回归器的训练目标要除以它，所以它决定训练时各个信噪比的样本占多大分量。</div>
<div><b>合并高斯先验</b>在两个数据集的训练数据上一起拟合的一个高斯先验，联合回归器用它算起点和尺度图。与扩散先验 B⁺ 无关。</div>
<div><b>对照回归器</b>只用一个数据集训练、但用合并高斯先验的回归器。</div>
<div><b>先验部分、混合部分</b>联合回归器的损失拆成两段：只换成合并高斯先验的代价，和再加入另一个数据集的代价。</div>
<div><b>DT</b>为某一个降采样设置专门训练的回归器。</div>
<div><b>单独训练、联合训练</b>只在一个数据集上训练的模型，和在两个数据集上一起训练的模型。</div>
<div><b>± SE</b>配对差的标准误，按源图像（花）或录制段（HSI-Drive）聚类。差别超过 2 SE 才算数。</div>
<div><b>设备 2</b>另一台传感器，没有任何网络在它上面训练过。</div>
<div><b>混合先验</b>两个数据集各自的高斯先验按权重混合。权重按每个 cube 的读数算，看它更像哪个数据集。</div>
<div><b>种子</b>训练时的随机种子，决定网络的初始权重和训练数据的顺序。换种子重训一次，可以看出结果里有多少是偶然。</div>
<div><b>种子标准差</b>同一个网络换种子后，四个信噪比平均的对数误差变化多少，用来判断两个网络的差别是不是偶然。</div>
</div>
</section>

<section id="stride">
<h2>带噪声的空间降采样</h2>
<p class="lead">降采样指只保留每 4×4 或 8×8 个像素里的一个读数。之前和 B⁺ 比较的回归器从没见过缺失像素，误差有 {num(zs[0], 0)}–{num(zs[1], 0)} %，那个比较说明不了问题。这里为三个设置各训练一个回归器，三个设置就是 B⁺ 被评测过的那三个。</p>
<figure>
<p class="charthead">50 个测试 cube 的平均误差</p>
{legend([(n, col, 'sq') for _, n, col in series_a])}
<div class="scroll">{chart_a}</div>
<figcaption>回归器用验证损失最低的那一轮。B⁺ 和插值是之前 Phase 3b 的记录，没有重跑，测的是同一批 cube 和同一份噪声。</figcaption>
</figure>
{tab_a}
<p>降 4 倍、30 dB 是之前唯一对扩散有利的降采样结果：B⁺ {num(cs['stride_4_30']['means']['Bp'], 2)} %，插值 {num(cs['stride_4_30']['means']['L_interp_plain'], 2)} %。专门训练的回归器做到 {num(cs['stride_4_30']['means']['DT'], 2)} %。</p>
<div class="remark"><b>这个比较不对称，实验前就写明了。</b>回归器每个设置单独训练，事先知道降采样倍数和噪声大小。B⁺ 在所有设置里是同一个先验，从没见过缺失像素，还能给出不确定性。所以结论是：在降采样上，扩散的好处是不用重训，代价是误差高 {p0(min(more))}–{p0(max(more))} %。</div>
<h3>对照：换成最后一轮</h3>
<p>三个回归器都过拟合了：训练损失一直下降，验证损失中途转为上升。降 8 倍最明显，第 {cs['stride_8_60']['DT_checkpoint']['epoch']} 轮之后就开始上升。上面用的是验证损失最低的一轮，这是实验前定好的规则。换成第 100 轮的结果如下。</p>
{tab_e}
<p>对 B⁺ 的结论不变。但降 8 倍时，第 100 轮的回归器不再比插值好（{signed(e8['diff'], 2)} ± {num(e8['se'], 2)}）。</p>
</section>

<section id="two">
<h2>花 + HSI-Drive：一个模型管两个数据集</h2>
<p class="lead">第二个数据集是 HSI-Drive v1.1：276 张行车场景的高光谱图像，切成 64×64 的块，按录制段划分训练和测试，测试用的录制段在训练里没有出现过。传感器和噪声都是仿真的，和花数据集用同一套。</p>
<p>训练了三组模型，每组一个回归器和一个扩散先验，网络、损失、训练轮数都相同：只用花的（已有的 Phase 3 模型）、只用 HSI-Drive 的、两个数据集一起的。联合训练每轮各看 9,000 个样本，所以每个数据集被看到的次数和单独训练时一样。没有给任何模型数据集的标签。</p>

<h3>联合训练让谁变差</h3>
<figure>
<p class="charthead">联合训练的误差 ÷ 单独训练的误差</p>
{legend([(n, col, 'ln') for _, n, col, _ in ser_b])}
<div class="scroll">{chart_b}</div>
<figcaption>1.00 表示联合训练没有带来损失。竖线是 ±2 SE。回归器在两个数据集上都变差，HSI-Drive 上噪声越大越明显。B⁺ 都在 1.00 附近，偏离最大的是{DOM[bmax[1]]}上 {bmax[2]} dB 的 {pct(bmax[0])}。</figcaption>
<details class="data"><summary>图中的数值</summary>{data_table(panels_b, ser_b)}</details>
</figure>
{tab_q1}
<p>实验前定的规则：回归器的比值加 2 SE 不超过 1.05 才算够用，减 2 SE 仍超过 1.05 算不够用。八个格子里六个不够用，两个 60 dB 的格子未定，所以总的答案是否。</p>

<h3>作为同一个模型，谁更好</h3>
<figure>
<p class="charthead">B⁺ 的误差 ÷ 回归器的误差</p>
{legend([('单独训练的一对', C_SPEC, 'dash'), ('联合训练的一对', C_JOINT, 'ln')])}
<div class="scroll">{chart_c}</div>
<figcaption>低于 1.00 是扩散更好，高于 1.00 是回归更好。竖线是 ±2 SE。联合训练的线整体低于单独训练的线，也就是扩散的相对位置变好了。</figcaption>
<details class="data"><summary>图中的数值</summary>{data_table(panels_c, ser_c)}</details>
</figure>
{tab_q3}
<p>单独看 HSI-Drive，回归器一直到 30 dB 都比扩散好，这和花上不一样（花上 60 dB 打平，40 dB 回归略好）。联合训练以后，两个数据集上扩散开始占优的信噪比都上移了一档。</p>
<div class="thm"><span class="lbl">实验前登记的第二个问题</span>
<p>数据变宽是否对扩散有利？量的是 B⁺ ÷ D 从单独训练到联合训练的变化，四个信噪比取平均。</p>
{tab_q2}
<p>两个数据集上都是扩散得益。分开看，几乎全部来自回归器误差变大，B⁺ 的误差只变了 {p0(min(parts_b))}–{p0(max(parts_b))} %。</p></div>
<details class="data"><summary>全部误差（RMSE，%）</summary>{tab_all}</details>

<h3>换到没见过的数据集</h3>
<p>把只在花上训练的回归器和扩散先验直接用到 HSI-Drive 的测试块上。</p>
{tab_x}
<p>错的先验和错的回归器坏得一样厉害，而且 B⁺ 给出的不确定性也不可信了：标称 90 % 的区间覆盖不到一半。在 60 dB，连线性估计都比两个网络好。</p>

<h3 id="control">回归器为什么变差：对照实验</h3>
<p>回归器不直接看传感器读数。它的输入是线性估计，目标是对线性估计的修正，而线性估计用的是单个高斯先验。两个数据集混在一起不是一个高斯能描述的：联合模型的线性估计比单独模型的差 {p0(lin['F'][0])}–{p0(lin['F'][1])} %（花）和 {p0(lin['V'][0])}–{p0(lin['V'][1])} %（HSI-Drive）。扩散先验不用这个起点。</p>
<p>为了分清是先验的问题还是数据混合的问题，又训练了两个对照回归器：各只用一个数据集，但换成合并高斯先验，其余和 HSI-Drive 单独模型、联合模型完全一样。设计、判定规则和预测在训练前提交。换先验同时换掉了两样东西：线性起点和尺度图。联合回归器的损失于是拆成两段：</p>
<ul class="plain">
<li><b>先验部分</b>：对照回归器比单独训练的差多少。数据没变，只换了高斯先验。</li>
<li><b>混合部分</b>：联合回归器比对照回归器再差多少。高斯先验相同，只多了另一个数据集。</li>
</ul>
<figure>
<p class="charthead">回归器的误差 ÷ 单独训练的回归器的误差</p>
{legend([(n, col, 'dash' if dsh else 'ln') for _, n, col, dsh in ser_d])}
<div class="scroll">{chart_d}</div>
<figcaption>虚线离 1.00 的距离是先验部分，实线和虚线之间的距离是混合部分。竖线是 ±2 SE。</figcaption>
<details class="data"><summary>图中的数值</summary>{data_table(panels_d, ser_d)}</details>
</figure>
{tab_sh}
<p>四个信噪比合起来，先验部分占总损失的 {num(sh['F']['share'], 2)}（花）和 {num(sh['V']['share'], 2)}（HSI-Drive），混合部分占其余。两部分各自都是其标准误的 7–11 倍。实验前定的规则是：先验部分比例的 95 % 区间（按源图像或录制段整组重抽样的 bootstrap）整体高于一半，判为“主要是先验”；整体低于一半，判为“主要是数据混合”；否则判为“两者都有”。按这个规则，两边都判为“主要是先验”。</p>
<div class="thm warn"><span class="lbl">这个判定只是勉强过线，不能说哪一部分更大</span>
<p>区间下限只比一半高 {num(sh['F']['lo'] - 0.5)}（花）和 {num(sh['V']['lo'] - 0.5)}（HSI-Drive）。对照回归器的误差只要整体按比例低 {num(shift['F'][0], 2)} % 和 {num(shift['V'][0], 2)} %（比如 2.000 % 变成 1.999 %），判定就会变成“两者都有”；按比例低 {num(shift['F'][1], 1)} % 和 {num(shift['V'][1], 1)} %，比例本身就会低于一半。区间只反映测试数据的抽样，不反映重新训练的波动，而本项目的传感器回归器从没做过种子重复。唯一有逐网络测试记录的换种子重复，是另一个任务的回归器（近无噪声的 ×4 空间降采样，种子 42 和 43）：在同样这 50 个花测试 cube 上，选定的那一轮差 {SEED['ep17_50']} %，第 100 轮差 {SEED['ep100_50']} %（全部 200 个 cube 上 {SEED['ep17_200']} %）。这些都远大于第一个门槛；只有 {SEED['ep17_50']} % 超过第二个。这只说明波动的量级。<b>更新：</b>后来的种子重复量到，这些传感器回归器换种子要差 {p0(math.exp(s1min))}–{p0(math.exp(s1max))} %，比这里引用的大得多。两个种子平均后仍分不出哪部分更大（见<a href="#seed">种子重复</a>）。</p>
<p>以下是事后分析，不是实验前定的。换几种同样合理的汇总方式，判定会变成“两者都有”：用平均误差之比代替逐 cube 对数比（花 0.58，区间 0.48–0.67；HSI-Drive 0.48，区间 0.39–0.54），或在 HSI-Drive 上不按录制段聚类做 bootstrap（0.47–0.60），或去掉四个信噪比中的任意一个（多数情况）。也有不改变判定的，比如对 HSI-Drive 12 个录制段做小样本修正，下限正好落在 0.5 附近。</p></div>
<p>分信噪比看（实验前定的是只报告、不判定）：</p>
<ul class="plain">
<li><b>HSI-Drive 的 60 dB 是例外。</b>对照回归器反而比单独训练的好 {p0(v60c['ratio'])} %（{signed(v60c['log'], 3)} ± {num(v60c['se'])}，对数尺度），12 个录制段里 11 个都是这样，所以不是测试数据抽样的偶然。可它的线性起点明显更差（{num(CM['V_device1_60']['L_pooled'], 2)} % 对 {num(CM['V_device1_60']['L_specialist'], 2)} %），所以不是起点的功劳。一个可能的原因是尺度图：合并先验把 HSI-Drive 训练时 60 dB 样本的分量相对 20 dB 提高了约一半，这和“高信噪比变好、低信噪比变差”的走势一致。这个解释没有验证过，也不能排除换随机种子重新训练带来的波动（每个网络只训练了一次）。<b>更新：</b>换种子 43 后这个反常没有出现（先验部分 {pct(math.exp(sr['S1']['PV_on_V']['cells']['device1_60']['log'] - sr['S1']['V_on_V']['cells']['device1_60']['log']) * CC['V_device1_60']['C']['ratio'])}），它是种子 42 那一对网络的特点。</li>
<li><b>花上先验部分忽高忽低</b>（40 dB {pct(CC['F_device1_40']['C']['ratio'])}，30 dB {pct(CC['F_device1_30']['C']['ratio'])}）。事后以花的 B⁺ 为参照看，花的单独训练模型本身在各信噪比上就不平滑，对照模型和联合模型都很平滑，所以这多半是单独训练那一次的特点；但只有一个种子，原因分不清。<b>更新：</b>两个种子上 40 dB 的先验部分都明显大于 30 dB，所以不是 D_F 那一次的特点。事后的一个弱提示：以花的 B⁺ 为参照，从 60 到 40 dB，用花先验的网络变化 −0.05 到 +0.04，用合并先验的上升 +0.05 到 +0.14，线性起点之比也在 40 dB 最大。</li>
<li><b>设备 2 上损失几乎全是先验部分</b>（花 {pct(CC['F_device2_30']['C']['ratio'])} 对 {pct(CC['F_device2_30']['X']['ratio'])}，HSI-Drive {pct(CC['V_device2_30']['C']['ratio'])} 对 {pct(CC['V_device2_30']['X']['ratio'])}）。</li>
</ul>
<details class="data"><summary>每个设置的误差（RMSE，%）和两段损失</summary>{tab_cc}</details>
<div class="thm"><span class="lbl">这对“数据变宽对扩散有利”意味着什么</span>
<p>联合回归器的损失大约一半来自这个回归器的设计：它的输入和训练目标都依赖一个高斯先验，两个数据集合成一个高斯就吃亏。按实验前登记的后果，在试过起点更好的联合回归器（比如用两个高斯的混合做先验，或者不用线性起点）之前，“数据变宽对扩散有利”只对这个回归器成立，不能当作一般结论；判定读成“两者都有”也一样。另一半是数据混合本身的代价，它不为零：事后比较，混合部分（花 {p0(CD['F']['X']['ratio'])} %、HSI-Drive {p0(CD['V']['X']['ratio'])} %）比扩散先验的联合损失（{p0(math.exp(prior_part['F']))} %、{p0(math.exp(prior_part['V']))} %）大。</p>
<p>事后的粗略算术，不是实验结果：如果联合回归器只损失混合部分，B⁺ ÷ D 仍会下降，但只降约 {p0(q2x['F'])} %（花）和 {p0(q2x['V'])} %（HSI-Drive），不是 {p0(Q2['F']['ratio'])} % 和 {p0(Q2['V']['ratio'])} %。这个算法假设联合模型能用上各数据集自己的先验，而没有数据集标签它做不到；混合部分是在合并高斯先验下量的，换了先验不一定一样大；它还继承了涉及的四个网络各只训练一次的随机性。</p>
<p><b>更新：</b>这里留下的问题由<a href="#mix">混合先验回归器</a>回答了：起点改成各数据集自己的先验后，联合回归器仍然输给单独训练的，数据变宽仍然对扩散有利。这在 HSI-Drive 上超出种子波动，在花上没有。另外，两个种子平均后，花上的混合部分（{pct(S2['F']['X']['ratio'])}）和扩散先验的联合损失（{pct(math.exp(prior_part['F']))}）差不多大，不再更大。</p></div>
<p>训练本身没有发现问题：没有跳过的步，新旧模型的训练参数只差数据和先验文件，三个回归器的选定轮次都在后段（85、98、99；对照的两个是 {cc['checkpoints']['F']['epoch']} 和 {cc['checkpoints']['V']['epoch']}），测试数据和训练数据没有重叠。对照实验的全部数字由独立的代码重算过，结果一致。花的单独训练模型是在另一台机器上训练和评测的：它的 50 个测试 cube 的线性估计在本机重算，与旧记录一致；五个回归器（含它；联合回归器在两个数据集上各算一次）各在 60 和 20 dB、3 个 cube 上用本机 CPU 重跑，共 36 个值，也与记录一致（最大差 5.6e-4）。</p>
</section>

<section id="mix">
<h2>混合先验做起点的联合回归器</h2>
<p class="lead">对照实验说明，联合回归器的损失约有一半来自合并高斯先验。这里换一个更好的起点：两个数据集各自的高斯先验组成混合先验。每个 cube 由读数算出它属于哪个数据集的权重，起点和尺度图按权重组合。网络、数据和训练都与联合回归器 D_M 相同，只换先验。设计、判定规则和预测在训练前提交。</p>
<p>测试时，500 个 cube-设置里有 497 个的权重完全落在自己的数据集上，起点与单独训练的模型逐位相同。只有花在 20 dB 时有 {wrongF['n_wrong']} 个 cube 判错。所以 D_X 实际上知道每个测试 cube 属于哪个数据集，联合扩散先验 B⁺_M 不知道，这个比较偏向回归器。训练时的快照模式下判错多得多：约 19 % 的花样本和 38 % 的 HSI-Drive 样本拿到了另一个数据集的起点。</p>
<figure>
<p class="charthead">联合训练的模型误差 ÷ 单独训练的模型误差（种子 42）</p>
{legend([(n, col, 'dash' if dsh else 'ln') for _, n, col, dsh in ser_e])}
<div class="scroll">{chart_e}</div>
<figcaption>竖线是 ±2 SE。HSI-Drive 上，混合先验的 D_X（蓝）明显低于合并先验的 D_M（绿）；花上两条线交错（D_X 在 30 和 20 dB 更高，40 dB 略低），都明显高于 1.00。联合扩散先验（橙色虚线）都在 1.00 附近。</figcaption>
<details class="data"><summary>图中的数值</summary>{data_table(panels_e, ser_e)}</details>
</figure>
{tab_e3}
<div class="thm"><span class="lbl">实验前登记的主问题</span>
<p>用混合先验的联合回归器，数据变宽是否仍对扩散有利？量法和 Phase 3d 相同：B⁺ ÷ D 从单独训练到联合训练的变化，四个信噪比平均。</p>
{tab_qx2}
<p>两个数据集、两个种子都是扩散得益。加上回归器的种子波动后，HSI-Drive 的变化离 0 有 {num(yard['V']['QX2'], 1)} 个标准差，花上只有 {num(yard['F']['QX2'], 1)} 个（换一种种子标准差的算法，最多到 1.95），不到两个。所以这个答案在 HSI-Drive 上成立，在花上没有确立。</p></div>
<h3>D_X 和 D_M 比，两个种子</h3>
<p>两个网络取同一个种子的那一次相比：</p>
{tab_xm}
<p>HSI-Drive 上 D_X 比 D_M 好约 {p0(xm[('V', 42)][1]['ratio'])} %，两个种子几乎一样。两个种子平均（事后计算），D_M 相对单独训练的损失还剩 {num(rem2['V'], 2)}，也就是补回了约一半；种子 42 时（实验前登记的量）还剩 {num(ED['V']['remaining_share']['share'], 2)}。花上 D_X 在两个种子上都不比 D_M 好，尽管它的起点误差低 11–27 %。原因没有检验，有三种可能：一个网络同时管两个数据集本身的代价；快照模式下判错数据集的训练样本（带花先验起点的快照样本里约三分之一其实来自 HSI-Drive）；L1 损失按 1 ÷ 尺度加权，混合先验下低信噪比时 HSI-Drive 样本的分量约是花样本的 1.4 倍。</p>
<details class="data"><summary>监控集上的诊断（仅报告）：按测量模式和数据集归属分组</summary>{tab_dg}<p>1,600 个监控 cube，训练时第 0 轮的抽样。D_X 比 D_M 多出的误差集中在快照模式的样本上，判错的最多；但判对的顺序模式花样本上，D_X 和 D_M 都比 D_F 差 16–18 %，D_M 并不判别数据集，所以这不能区分上面几种可能。</p></details>
</section>

<section id="seed">
<h2>种子重复：每个回归器换一个随机种子</h2>
<p class="lead">之前每个回归器只训练了一次（种子 42）。这里六个回归器各用种子 43 再训练一次。另外在本机用花的单独训练模型 D_F 的种子 42 配方重训一次，因为 D_F 原来是在另一台机器、较早的代码上训练的。扩散先验没有重复。设计、判定规则和预测在训练前提交。</p>
<p class="charthead">种子 43 的误差 ÷ 种子 42 的误差（同一批测试数据）</p>
{tab_s1}
<p>种子标准差（对数尺度）：花 {num(SG['F'])}，HSI-Drive {num(SG['V'])}；我预测不超过 0.01。只在花上训练的两个回归器变得最多，联合训练的变得最少。但每个网络只有一对，这只是观察。D_F 一共有三次训练：原来那一次最好；本机同种子重训差 {p0(dfm['rerun_vs_other_machine']['ratio'])} %，几乎都在 30 dB 以下；种子 43 再差 {p0(dfm['seed43_vs_rerun']['ratio'])} %。每种情况只有一次训练，分不清机器、代码、种子和偶然各占多少。HSI-Drive 的 D_V 反过来，种子 43 那次更好。</p>
<h3>之前的判定在两个种子上</h3>
{tab_s3}
<p>四个答案都没变。按实验前的规定，判定以种子 42 为准。有三个格子的判定变了，标为对种子不稳：Phase 3d 花 30 dB 从“否”变“未定”；混合先验 HSI-Drive 60 dB 和 30 dB 从“未定”变“否”。</p>
<div class="thm warn"><span class="lbl">实验前定的标准：差别在两倍种子标准差以内，不算设计带来的效应</span>
<p>上表的 ± 只算测试数据的抽样。把回归器的种子波动也算进去（事后按这个标准）：</p>
{tab_yd}
<p>HSI-Drive 上每一项都超过两个标准差，多数远超；混合先验的 B⁺ ÷ D 变化只是略超（{num(yard['V']['QX2'], 1)}，换一种种子标准差算是 2.3）。</p>
<p>花上的数用的是实验前定的种子标准差，它包含了 D_F 换机器的差别。不含这部分时，联合回归器的损失到 2.0–2.5 个标准差，正好在边界上。两个 B⁺ ÷ D 的变化不论怎么算都不到 2。“一个回归器够用吗”是按格子判的：Phase 3d 花 40 dB 那一格（判“否”）不论怎么算都超过两个标准差（{num(ST['Q1']['F_device1_40']['log'] / SG['F'], 1)} 个）。花上如果拿 D_F 种子 43 那次配 D_M 种子 42 那次，Phase 3d 的问题会判成“没有可检测的变化”。</p>
<p>所以：“一个回归器管两个数据集更差”在 HSI-Drive 上成立，在花上 40 dB 成立、其余在边界上。“数据变宽对扩散有利”在 HSI-Drive 上成立，在花上两个种子方向一致，但没有确立。扩散先验没有重复，它那一侧的波动不知道，只会让不确定性更大。</p></div>
<h3>对照实验在两个种子上</h3>
{tab_s2}
<p>两个数据集都分不出哪部分更大，按实验前的规定读作“两者都有，大约各一半”。HSI-Drive 上，8 种单种子组合里先验部分和混合部分都大于零，先验部分略大（{num(S2['V']['share']['share'], 2)}）。花上，总损失本身只有一个种子标准差左右：比例的置信区间是整条实数轴，两部分连正负都定不了。</p>
</section>

<section id="pred">
<h2>预测对照</h2>
<p class="lead">每组实验开始前都把预测写进了设计文档并提交。下面是逐条对照。</p>
{tab_p}
<p>联合回归器的预测背后有一个论证：对 RMSE 来说，混合分布下的条件均值仍然是最优估计，所以回归器不应该因为见到两个数据集而吃亏。这个论证说的是最优解，训练出来的联合回归器离它的专门模型有 {p0(min(dD['F'][0], dD['V'][0]))}–{p0(max(dD['F'][1], dD['V'][1]))} % 的距离。对照实验表明，这段距离约有一半在只见一个数据集时就已出现（来自合并高斯先验）；真正“见到两个数据集”的代价，即混合部分，是 {p0(CD['F']['X']['ratio'])} %（花）和 {p0(CD['V']['X']['ratio'])} %（HSI-Drive），仍然不为零。</p>
</section>

<section id="limits">
<h2>局限</h2>
<ul class="plain">
<li>回归器各训练了两个随机种子（42 和 43），扩散先验只有一个。种子标准差只由每个数据集 4 个值估计，很粗。一种网络大小，100 轮。</li>
<li>混合先验回归器实际上知道每个测试 cube 的数据集，联合扩散先验不知道。数据集多了或者没有标签时，混合先验要换一种方式拟合。</li>
<li>所有测量都是仿真的。</li>
<li>两个数据集是很小的变宽，结论不能直接推到更多数据集。</li>
<li>HSI-Drive 只有 12 个测试录制段（36 个训练），所以它那一侧的误差范围更宽。它的真值里带有相机自己的噪声。</li>
<li>HSI-Drive 的 25 个波段是按序号放到项目的 31 波段轴上的，和传感器响应矩阵用的波长并不对应。所以它是第二种光谱分布，不代表恢复真实的行车光谱。</li>
<li>只用了 HSI-Drive v1.1（276 张），没有用 v2。</li>
<li>降采样的回归器不给不确定性，所以 B⁺ 在不确定性上的结果没有被比较。随机缺失像素的两个设置有同样的问题，这次没有做。</li>
<li>降采样里，选轮次用的验证集和测试 cube 有共同的源图像。第 100 轮的对照结论相同。</li>
<li>对照实验：先验部分和混合部分只沿一条路径拆分，混合部分是在合并高斯先验下量的，换别的先验时不一定一样大，两者的交互全算进先验部分。它也分不开线性起点和尺度图。</li>
<li>花的单独训练模型是在另一台机器、较早的代码上训练的（选第 85 轮，对照选第 96 轮），和对照不是严格配对，相当于花一侧多了一份随机性；种子重复里同一配方在本机重训差 {p0(dfm['rerun_vs_other_machine']['ratio'])} %。它的训练数据内容没有核对过，只核对了文件名。</li>
<li>花测试 cube 的 45 张源图像都在选轮次用的验证集里（三个花回归器相同，不影响拆分）；HSI-Drive 12 个测试录制段里有 3 个与训练录制段属于同一场景代码，但不是同一段录制。</li>
</ul>
</section>

<footer>
<p>除下列几处外，数字由 <code>docs/analysis/phase3cd_page/build_page.py</code> 从下列报告生成：<code>report__p3c_downsample_DT.json</code>、<code>report__p3c_downsample_DT_ep100.json</code>、<code>report__p3d_two_domains.json</code>、<code>report__p3d_centre_control.json</code>、<code>report__p3e_mixture_prior.json</code>、<code>report__p3s_seed_repeat.json</code> 和 <code>diag__p3e_monitoring.json</code>（在 <code>results/residual_warmstart/sensor/</code> 下，各只写一次）。D_X ÷ D_M 的同种子对比由评测记录直接算出。手写的是：换种子重复的 1.6 % / 0.4 % / 0.5 %（<code>results/residual_warmstart/eval/regress/d4/</code> 下的记录）；选定轮次和训练时长（训练日志）；HSI-Drive 60 dB 的 11/12 个录制段、尺度图权重“约一半”、事后汇总方式的区间、36 个重跑值和线性估计的重算（2026-12-19 的独立核对，见 Phase 3d 结果说明 §9）；训练中判错数据集的比例、损失权重 1.4 倍、起点误差低 11–27 %、花上比例区间为整条实数轴、不同种子标准差算法下的倍数、单种子组合下的判定和 40 dB 的走势（Phase 3e 和种子重复结果说明里的核对）。</p>
<p>实验前的设计：<code>docs/superpowers/specs/2026-12-17-noisy-downsampling-trained-regressor-design.md</code>、<code>2026-12-17-two-dataset-design.md</code>、<code>2026-12-19-mixture-prior-regressor-design.md</code>、<code>2026-12-19-seed-repeat-design.md</code>。结果说明和核对记录：<code>docs/superpowers/plans/</code> 下同名的 <code>-RESULTS.md</code>。</p>
</footer>
"""
    head = ('<!DOCTYPE html>\n<html lang="zh-CN">\n<head>\n<meta charset="utf-8">\n<meta name="viewport" content="width=device-width, initial-scale=1">\n'
            '<title>Phase 3c / 3d / 3e 结果</title>\n'
            '<meta name="claude:search" content="高光谱重建项目 Phase 3c 和 3d 的结果报告。比较专门训练的回归器和测量引导的扩散先验在带噪声空间降采样下的误差，'
            '以及在花数据集和 HSI-Drive 两个数据集上联合训练时各自损失多少，并用对照实验把回归器的损失拆成合并先验造成的部分和数据混合造成的部分；再用混合先验做联合回归器的起点，并把所有回归器换一个随机种子重训，检验结论是否稳定。单栏长文，含五张图和若干数据表，另有实验前预测与实际结果的对照。">\n'
            '<link rel="preconnect" href="https://fonts.googleapis.com">\n<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>\n'
            '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600;700&display=swap">\n'
            '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Noto+Sans+SC:wght@400;500;700&display=swap">\n'
            '<style>' + CSS + '</style>\n</head>\n<body>\n<main>')
    return head + body + '</main>\n<div id="tip" hidden></div>\n<script>' + JS + '</script>\n</body>\n</html>\n'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', default=os.path.join(REPO, 'docs', 'phase3cd_results.zh.html'))
    a = ap.parse_args(argv)
    page = build()
    with open(a.out, 'w', encoding='utf-8') as f:
        f.write(page)
    print(f'wrote {a.out} ({len(page.encode("utf-8"))} bytes)')


if __name__ == '__main__':
    main()
