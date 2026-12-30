#!/usr/bin/env python3
"""Script de validation automatique de la base annotée (livrable obligatoire, A.5).

Usage :
    python scripts/validate_annotations.py --root data/Groupe_XX_ACR5
    python scripts/validate_annotations.py --root data/Groupe_XX_ACR5 --patient-regex "^(P\\d+)"

Code de sortie 0 si la base est valide, 1 sinon (utilisable avant chaque entraînement).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import PatientResolver  # noqa: E402
from src.validation import validate_dataset  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="dossier contenant images/ et labels/")
    ap.add_argument("--n-classes", type=int, default=1)
    ap.add_argument("--patient-regex", default=r"^([^_\-]+)")
    ap.add_argument("--patient-csv", default=None, help="CSV image,patient_id (optionnel)")
    ap.add_argument("--no-overlays", action="store_true")
    args = ap.parse_args()

    df, rep = validate_dataset(Path(args.root), args.n_classes,
                               PatientResolver(args.patient_regex, args.patient_csv),
                               write_overlays=not args.no_overlays)
    print(f"Images : {rep['n_images']} | labels : {rep['n_labels']} | patients : {rep['n_patients']} "
          f"| boîtes : {rep['n_boxes']} | sans lésion : {rep['n_images_sans_lesion']}")
    print(f"OK : {rep['n_ok']} | avertissements : {rep['n_avertissements']} | erreurs : {rep['n_erreurs']}")
    if rep["labels_orphelins"]:
        print("Labels sans image :", ", ".join(rep["labels_orphelins"]))
    problems = df[df["statut"] != "OK"]
    for r in problems.itertuples():
        print(f"  [{r.statut}] {r.image} : {r.problemes}")
    print("BASE VALIDE" if rep["valide"] else "BASE NON VALIDE : corriger les erreurs ci-dessus")
    sys.exit(0 if rep["valide"] else 1)


if __name__ == "__main__":
    main()
