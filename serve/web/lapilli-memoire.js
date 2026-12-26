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
