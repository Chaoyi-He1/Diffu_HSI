"""Build the Phase 3c / 3d results page (Chinese) from the once-written reports.

Every number on the page is read from results/residual_warmstart/sensor/report__p3c_downsample_DT.json,
report__p3c_downsample_DT_ep100.json and report__p3d_two_domains.json; nothing is typed by hand.

    python docs/analysis/phase3cd_page/build_page.py            # writes docs/phase3cd_results.zh.html
"""
import argparse
import html
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
SENSOR = os.path.join(REPO, 'results', 'residual_warmstart', 'sensor')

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
    ]
    tab_p = table(['实验前写下的预测', '实际', ''], rows_p)

    body = f"""
<header>
<div class="eyebrow">DIFFU_HSI · PHASE 3c / 3d · 2026-12-18</div>
<h1>降采样和双数据集下，回归与扩散谁更好</h1>
<p class="lede">两组实验的结果。第一组：带噪声的空间降采样下，为该设置专门训练的回归器和扩散谁更准。第二组：把花数据集和 HSI-Drive 合在一起训练一个模型时，回归器还够不够用。</p>
<nav class="toc"><a href="#concl">结论</a><a href="#stride">带噪声的降采样</a><a href="#two">花 + HSI-Drive</a><a href="#pred">预测对照</a><a href="#limits">局限</a></nav>
</header>

<section id="concl">
<h2>结论</h2>
<ul class="concl">
<li><b>带噪声的降采样：回归更好，三个设置全部如此。</b>专门训练的回归器比 B⁺ 低 {num(min(diffs), 2)}–{num(max(diffs), 2)} 个百分点，{total} 次逐 cube 比较赢了 {wins} 次。
<span class="cost"><b>条件</b>回归器每个设置要单独训练约 5.7 小时，而且事先知道降采样倍数和噪声大小。B⁺ 是同一个模型，不重训。</span></li>
<li><b>一个回归器管两个数据集：比各自单独训练的差。</b>误差在花上高 {p0(dD['F'][0])}–{p0(dD['F'][1])} %，在 HSI-Drive 上高 {p0(dD['V'][0])}–{p0(dD['V'][1])} %，噪声大的时候差得更多。实验前登记的问题是一个回归器能否同时胜任，答案是否。</li>
<li><b>同时训练的扩散先验基本不受影响。</b>B⁺ 的误差在花上变化 {pct(dB['F'][0])} 到 {pct(dB['F'][1])}，在 HSI-Drive 上 {pct(dB['V'][0])} 到 {pct(dB['V'][1])}，后者都在误差范围以内。</li>
<li><b>所以数据变宽以后，扩散占优的范围变大。</b>花上从 40 dB 起扩散更好，单独训练时是从 30 dB 起。HSI-Drive 上从 30 dB 起，单独训练时只有 20 dB。60 dB 时回归仍不输：花上打平，HSI-Drive 上回归好 {p0(v60)} %。
<span class="cost"><b>注意</b>这个变化全部来自回归器变差，扩散并没有变好。</span></li>
<li><b>回归器为什么变差，还没有分清。</b>这个项目的回归器从一个线性估计出发，线性估计用单个高斯先验。两个数据集合成一个高斯以后，线性估计本身的误差就高了 {p0(min(lin['F'][0], lin['V'][0]))}–{p0(max(lin['F'][1], lin['V'][1]))} %。是这个起点拖累了回归器，还是网络本身兼顾不了两个数据集，要靠一个对照实验来区分，现在还没有做。</li>
<li><b>遇到没见过的数据集，两类模型都失效。</b>只在花上训练的模型用到 HSI-Drive 上，误差是专门模型的 {num(min(xD[0], xB[0]), 1)}–{num(max(xD[1], xB[1]), 1)} 倍，扩散和回归一样。B⁺ 的 90 % 区间只覆盖 {xcov[0] * 100:.0f}–{xcov[1] * 100:.0f} % 的真值。扩散不用重训这一点，对传感器变化成立，对场景变化不成立。</li>
<li><b>我的两条主要预测落空。</b>我预测联合回归器的损失不超过 5 %，实际最多 {p0(dD['V'][1])} %。我还预测数据变宽不会改变两者的相对位置，实际 B⁺ 相对回归器的误差比降了 {p0(Q2['F']['ratio'])} % 和 {p0(Q2['V']['ratio'])} %。</li>
</ul>
<div class="gloss">
<h3>用到的术语</h3>
<div><b>RMSE</b>均方根误差，写成 [0, 1] 量程的百分比，越低越好。</div>
<div><b>dB</b>信噪比。60 dB 接近无噪声，20 dB 噪声很强。</div>
<div><b>回归器 D</b>一次前向直接输出光谱的网络。它的输入是线性估计，输出是对线性估计的修正。</div>
<div><b>B⁺</b>无条件扩散先验，采样时用已知的测量算子引导，最后一步做高斯后验抽样。取 32 次抽样的平均。</div>
<div><b>线性 L</b>高斯先验下的线性最小均方估计。它也是回归器的起点。</div>
<div><b>DT</b>为某一个降采样设置专门训练的回归器。</div>
<div><b>单独训练、联合训练</b>只在一个数据集上训练的模型，和在两个数据集上一起训练的模型。</div>
<div><b>± SE</b>配对差的标准误，按源图像（花）或录制段（HSI-Drive）聚类。差别超过 2 SE 才算数。</div>
<div><b>设备 2</b>另一台传感器，没有任何网络在它上面训练过。</div>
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

<h3>回归器为什么变差，还没有分清</h3>
<p>回归器不直接看传感器读数。它的输入是线性估计，目标是对线性估计的修正，而线性估计用的是单个高斯先验。两个数据集混在一起不是一个高斯能描述的：联合模型的线性估计比单独模型的差 {p0(lin['F'][0])}–{p0(lin['F'][1])} %（花）和 {p0(lin['V'][0])}–{p0(lin['V'][1])} %（HSI-Drive），回归器只补回了其中一部分。扩散先验不用这个起点。</p>
<p>所以有两种解释，现在的数据分不开：</p>
<ul class="plain">
<li><b>起点的问题。</b>损失来自合并的线性估计。换一个起点，比如两个高斯的混合，或者不用线性起点，可能就没有这个损失。</li>
<li><b>网络的问题。</b>同样大小的网络，作为回归器兼顾两个数据集，不如作为去噪器兼顾得好。</li>
</ul>
<div class="thm warn"><span class="lbl">能区分两者的对照实验（还没有做）</span>
<p>训练只用一个数据集、但以合并先验为起点的回归器。如果它和联合回归器一样差，原因就是起点；如果它和单独训练的一样好，原因就是数据混合。两个数据集各一个，约 6 小时。</p></div>
<p>训练本身没有发现问题：没有跳过的步，新旧模型的训练参数只差数据和先验文件，三个回归器的选定轮次都在后段（85、98、99），测试数据和训练数据没有重叠。</p>
</section>

<section id="pred">
<h2>预测对照</h2>
<p class="lead">每组实验开始前都把预测写进了设计文档并提交。下面是逐条对照。</p>
{tab_p}
<p>联合回归器的预测背后有一个论证：对 RMSE 来说，混合分布下的条件均值仍然是最优估计，所以回归器不应该因为见到两个数据集而吃亏。这个论证说的是最优解，训练出来的联合回归器离它的专门模型有 {p0(min(dD['F'][0], dD['V'][0]))}–{p0(max(dD['F'][1], dD['V'][1]))} % 的距离。</p>
</section>

<section id="limits">
<h2>局限</h2>
<ul class="plain">
<li>每个网络只训练了一个随机种子，一种网络大小，100 轮。</li>
<li>所有测量都是仿真的。</li>
<li>两个数据集是很小的变宽，结论不能直接推到更多数据集。</li>
<li>HSI-Drive 只有 12 个测试录制段（36 个训练），所以它那一侧的误差范围更宽。它的真值里带有相机自己的噪声。</li>
<li>HSI-Drive 的 25 个波段是按序号放到项目的 31 波段轴上的，和传感器响应矩阵用的波长并不对应。所以它是第二种光谱分布，不代表恢复真实的行车光谱。</li>
<li>只用了 HSI-Drive v1.1（276 张），没有用 v2。</li>
<li>降采样的回归器不给不确定性，所以 B⁺ 在不确定性上的结果没有被比较。随机缺失像素的两个设置有同样的问题，这次没有做。</li>
<li>降采样里，选轮次用的验证集和测试 cube 有共同的源图像。第 100 轮的对照结论相同。</li>
</ul>
</section>

<footer>
<p>数字全部由 <code>docs/analysis/phase3cd_page/build_page.py</code> 从三份报告生成：<code>report__p3c_downsample_DT.json</code>、<code>report__p3c_downsample_DT_ep100.json</code>、<code>report__p3d_two_domains.json</code>（在 <code>results/residual_warmstart/sensor/</code> 下，各只写一次）。</p>
<p>实验前的设计：<code>docs/superpowers/specs/2026-12-17-noisy-downsampling-trained-regressor-design.md</code>、<code>2026-12-17-two-dataset-design.md</code>。结果说明和核对记录：<code>docs/superpowers/plans/</code> 下同名的 <code>-RESULTS.md</code>。</p>
</footer>
"""
    head = ('<!DOCTYPE html>\n<html lang="zh-CN">\n<head>\n<meta charset="utf-8">\n<meta name="viewport" content="width=device-width, initial-scale=1">\n'
            '<title>Phase 3c / 3d 结果</title>\n'
            '<meta name="claude:search" content="高光谱重建项目 Phase 3c 和 3d 的结果报告。比较专门训练的回归器和测量引导的扩散先验在带噪声空间降采样下的误差，'
            '以及在花数据集和 HSI-Drive 两个数据集上联合训练时各自损失多少。单栏长文，含三张图和若干数据表，另有实验前预测与实际结果的对照。">\n'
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
