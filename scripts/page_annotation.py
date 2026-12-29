"""Crée une page HTML autonome pour annoter les candidats (usé, propre, illisible).

    python scripts/page_annotation.py     # crée data/annotation.html

Chaque annotateur travaille seul, puis exporte son fichier CSV. Pour réunir les deux avis :
    python scripts/page_annotation.py --fusion avis_a.csv avis_b.csv
"""
import argparse
import base64
import csv
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image

from panneaux.classes import NOMS

PAGE = """<!DOCTYPE html>
<html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Annotation des panneaux usés</title><style>
:root{color-scheme:light;--encre:#1b1b1a;--discret:#5c5b57;--trait:#d9d8d2;--accent:#2a78d6}
*{box-sizing:border-box}body{margin:0;font:16px/1.5 system-ui,sans-serif;color:var(--encre);background:#fbfbf9}
main{max-width:640px;margin:auto;padding:20px 16px 40px}h1{font-size:20px;margin:0 0 4px}p{margin:4px 0;color:var(--discret)}
#vue{display:block;width:min(100%,400px);aspect-ratio:1;margin:16px auto 8px;border-radius:8px;background:#eee}
#nom{text-align:center;color:var(--encre);font-weight:600}.choix{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin:14px 0}
button{font:inherit;padding:12px 8px;border:1px solid var(--trait);border-radius:8px;background:#fff;color:var(--encre);cursor:pointer}
button:hover{border-color:var(--accent)}button:focus-visible,input:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
button[aria-pressed=true]{background:var(--accent);border-color:var(--accent);color:#fff}.bas{display:flex;gap:8px;flex-wrap:wrap;justify-content:space-between}
progress{width:100%;accent-color:var(--accent)}label{display:block;margin:10px 0}input{font:inherit;padding:8px;border:1px solid var(--trait);border-radius:8px}
</style></head><body><main>
<h1>Ce panneau est-il réellement usé ?</h1>
<p>Usé : décoloré, rouillé, sale, rayé, tagué ou couvert d'autocollants. Une photo floue, sombre, à l'ombre ou un panneau caché par des branches, ce n'est pas de l'usure. Répondez seul, sans voir les choix de l'autre.</p>
<label>Votre prénom <input id="qui" autocomplete="given-name"></label>
<progress id="barre" max="1" value="0"></progress><p id="compte" aria-live="polite"></p>
<img id="vue" alt=""><p id="nom"></p>
<div class="choix"><button data-v="1">Usé (U)</button><button data-v="0">Pas usé (P)</button><button data-v="x">Impossible à dire (I)</button></div>
<div class="bas"><button id="avant">← Précédent</button><button id="reprendre">Prochain sans réponse</button><button id="export">Exporter le CSV</button></div>
</main><script>
const D=__DONNEES__,K='annotation-panneaux-v1',$=s=>document.querySelector(s);
let e={qui:'',r:{}},i=0;try{e=JSON.parse(localStorage.getItem(K))||e}catch(_){}
const garder=()=>{try{localStorage.setItem(K,JSON.stringify(e))}catch(_){}};
const cle=d=>d.p+'-'+d.i,libre=()=>D.findIndex(d=>!(cle(d) in e.r));
function voir(){const d=D[i],n=Object.keys(e.r).length;$('#vue').src='data:image/png;base64,'+d.b;$('#vue').alt='Panneau : '+d.c;$('#nom').textContent=d.c;
$('#barre').max=D.length;$('#barre').value=n;$('#compte').textContent=`Photo ${i+1} sur ${D.length}, ${n} réponses`;
document.querySelectorAll('[data-v]').forEach(b=>b.setAttribute('aria-pressed',e.r[cle(d)]===b.dataset.v))}
function choisir(v){e.r[cle(D[i])]=v;garder();if(i<D.length-1)i++;voir()}
document.querySelectorAll('[data-v]').forEach(b=>b.onclick=()=>choisir(b.dataset.v));
$('#avant').onclick=()=>{if(i)i--;voir()};$('#reprendre').onclick=()=>{const k=libre();if(k>=0)i=k;voir()};
$('#qui').value=e.qui;$('#qui').oninput=x=>{e.qui=x.target.value;garder()};
addEventListener('keydown',x=>{if(x.target.id==='qui'||x.ctrlKey||x.metaKey)return;const v={u:'1',p:'0',i:'x'}[x.key.toLowerCase()];if(v)choisir(v);else if(x.key==='ArrowLeft')$('#avant').click()});
$('#export').onclick=()=>{const l=['partie,indice,use',...D.filter(d=>cle(d) in e.r).map(d=>[d.p,d.i,e.r[cle(d)]].join(','))].join('\\n');
const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([l],{type:'text/csv'}));a.download='annotation_'+(e.qui.trim().replace(/[^\\p{L}\\d]+/gu,'_')||'sans_nom')+'.csv';a.click()};
i=Math.max(0,libre());voir();
</script></body></html>"""


def lire(f):
    with open(f, encoding="utf-8-sig") as g:
        return {(l["partie"], int(l["indice"])): l["use"] for l in csv.DictReader(g)}


def fusionner(a, b, dossier, candidats=None):
    """Garde les accords et mesure le kappa de Cohen sur les réponses communes.

    Entraînement : l'avis donné sur un panneau vaut pour toutes ses photos. Test : chaque photo
    reçoit son propre numéro dans la colonne « panneau » ; donner le même numéro, à la main, aux
    photos d'un même panneau, pour que chacun compte une seule fois dans l'évaluation. Le fichier
    vérifié est annotations/panneaux_uses.csv.
    """
    photos = {}
    if candidats:
        with open(candidats) as f:
            photos = {(l["partie"], int(l["indice"])): l["photos"].split() for l in csv.DictReader(f)}
    a, b = lire(a), lire(b)
    communs = sorted(set(a) & set(b))
    if not communs:
        raise SystemExit("Aucune photo annotée par les deux personnes.")
    u, v = np.array([a[k] for k in communs]), np.array([b[k] for k in communs])
    accord = float((u == v).mean())
    hasard = sum(float((u == c).mean() * (v == c).mean()) for c in np.unique(np.concatenate([u, v])))
    kappa = 1.0 if hasard == 1 else (accord - hasard) / (1 - hasard)
    print(f"{len(communs)} photos | accord {100 * accord:.1f} % | kappa de Cohen {kappa:.2f}")
    for partie, nom in (("test", "uses_reels.csv"), ("train", "uses_reels_train.csv"),
                       ("web", "panneaux_web.csv")):
        if all(k[0] != partie for k in communs):
            continue
        garde = [k for k in communs if k[0] == partie and a[k] == b[k] and a[k] != "x"]
        with open(dossier / nom, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["indice", "use", "panneau"])
            w.writerows((i, a[k], k[1]) for k in garde for i in photos.get(k, [k[1]]))
        print(f"{partie} : {sum(a[k] == '1' for k in garde)} panneaux usés sur {len(garde)} -> {dossier / nom}")
    return accord, kappa


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--donnees", default="data/gtsrb64.npz")
    p.add_argument("--candidats", default="data/candidats_uses.csv")
    p.add_argument("--dossier", type=Path, default=Path("data"))
    p.add_argument("--nombre", type=int, default=200, help="photos par partie")
    p.add_argument("--fusion", nargs=2, metavar=("A", "B"))
    a = p.parse_args()
    if a.fusion:
        fusionner(*a.fusion, a.dossier, a.candidats)
        return
    with open(a.candidats) as f:
        lignes = list(csv.DictReader(f))
    with np.load(a.donnees) as d:
        images = dict(train=d["x_train"], test=d["x_test"])
    D = []
    for partie in ("test", "train"):
        choix = [l for l in lignes if l["partie"] == partie][:a.nombre]
        # Ordre mélangé : la note du réseau ne doit pas influencer l'annotateur.
        for j in np.random.default_rng(0).permutation(len(choix)):
            l, t = choix[j], io.BytesIO()
            Image.fromarray(images[partie][int(l["indice"])]).resize((192, 192), Image.LANCZOS).save(t, "PNG")
            D.append(dict(p=partie, i=int(l["indice"]), c=NOMS[int(l["classe"])],
                          b=base64.b64encode(t.getvalue()).decode()))
    sortie = a.dossier / "annotation.html"
    sortie.write_text(PAGE.replace("__DONNEES__", json.dumps(D, ensure_ascii=False)), encoding="utf-8")
    print(len(D), "photos :", sortie)


if __name__ == "__main__":
    main()
