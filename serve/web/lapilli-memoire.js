/* (Lapilli, v0.18) What this browser keeps for the page, under "lapilli.": the conversations, the settings, the key.
 *
 * A browser that blocks storage (cookies refused) keeps nothing: what the page writes then lasts until it closes, in `bloquee`.
 */
"use strict";

const memoire = {
  bloquee: null,                                     // a Map, from the first reading such a browser refuses
  lire(k, d) {
    let v = null;
    try { v = localStorage.getItem("lapilli." + k); } catch (e) { v = (this.bloquee ??= new Map()).get(k) ?? null; }
    try { return v === null ? d : JSON.parse(v); } catch (e) { return d; }
  },
  /** False when there is no room left. `tri` is JSON.stringify's: what is not written. */
  ecrire(k, v, tri) {
    let t;
    try { t = JSON.stringify(v, tri); localStorage.setItem("lapilli." + k, t); } catch (e) {
      if (!this.bloquee || t === undefined) return false;
      this.bloquee.set(k, t);
    }
    return true;
  },
  /** Where it is kept: `phrase`, unless this browser blocks storage. */
  dit(phrase) {
    return this.bloquee ? tr("Only until this page closes: this browser blocks storage.",
      "Jusqu'à la fermeture de la page seulement\u00a0: ce navigateur bloque le stockage.") : phrase;
  },
};

/** False in a browser that hides from a page what it draws, against trackers (Firefox's resistFingerprinting, on in LibreWolf): what is
 *  read back is noise, and no error says so. An image is then used as its file is. */
const toileFidele = () => {
  const cx = document.createElement("canvas").getContext("2d");
  cx.fillStyle = "#404040"; cx.fillRect(0, 0, 4, 1);
  return cx.getImageData(0, 0, 4, 1).data.every((v, i) => i % 4 === 3 || Math.abs(v - 64) < 9);
};

/** What another tab of this browser wrote joins this page's conversations. Each tab writes its whole list: the last one to write dropped
 *  what the others had begun. One this page is writing stays as it is here, and one missing there stays too: that tab may not know it (a
 *  deletion is told apart, below). */
function joindreConvs(autres) {
  if (Partage.actif() || Partage.attente() || !Array.isArray(autres)) return;                // the server keeps them
  const ici = new Map(convs.map((c) => [c.id, c])), ecrite = (enCours || compactage || {}).c;
  let change = false, ouverte = false;
  for (const a of autres) {
    const c = ici.get(a.id);
    if (c && (c === ecrite || !(a.modifie > c.modifie))) continue;
    nettoyerConv(a);
    if (c) Object.assign(c, a); else convs.push(a);
    change = true;
    if (a.id === courante) ouverte = true;
  }
  if (!change) return;
  convs.sort((a, b) => b.modifie - a.modifie);
  dessinerConvs();
  if (ouverte) dessinerFil();
}
addEventListener("storage", (e) => {
  if (typeof convs === "undefined") return;          // lapilli.js, still on its way, reads them all as it starts
  if (e.key === "lapilli.conversations") joindreConvs(memoire.lire("conversations", []));
  if (e.key !== "lapilli.supprimee" || !e.newValue || Partage.actif() || Partage.attente()) return;
  const {id} = JSON.parse(e.newValue), i = convs.findIndex((c) => c.id === id);
  if (i < 0 || convs[i] === (enCours || compactage || {}).c) return;
  convs.splice(i, 1);
  if (courante === id) {
    courante = null; dessinerFil();
    annonce("info", tr("Conversation deleted in another tab", "Conversation supprimée dans un autre onglet"), "", 5000);
  }
  dessinerConvs();
});
addEventListener("pageshow", (e) => { if (e.persisted) joindreConvs(memoire.lire("conversations", [])); });    // left, then come back to: it heard nothing
