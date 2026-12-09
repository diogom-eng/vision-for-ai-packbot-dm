#!/usr/bin/env python3
"""Calibração câmara -> base do Baxter por correspondência de pontos (Kabsch).

Entrada: CSV com uma linha por objeto de referência:
    nome,cam_x,cam_y,cam_z,base_x,base_y,base_z
  cam_*  = translação "t" do objeto em live_poses.json (metros, referencial da câmara)
  base_* = posição do MESMO ponto físico no referencial "base" do robô.
           A ponta da garra lida de /robot/limb/<braço>/endpoint_state só é
           equivalente ao centro do objeto se o offset entre ambos for
           conhecido e compensado. Caso contrário, o fit é um mapeamento
           empírico de alvo, não uma extrínseca câmara->robô rigorosa.

Saída: R_BASE_CAMERA, T_BASE_CAMERA prontos a colar em
capture_and_convert_fixed_gripper.py, e os resíduos por ponto.

Uso:
    python3 calibrar_camara_robo_kabsch.py pontos.csv
"""
import csv
import sys

import numpy as np


def kabsch(cam, base):
    cc, cb = cam.mean(axis=0), base.mean(axis=0)
    H = (cam - cc).T @ (base - cb)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    T = cb - R @ cc
    return R, T


def main(path):
    names, cam, base = [], [], []
    with open(path) as f:
        for row in csv.reader(f):
            if not row or row[0].startswith("#") or row[0] == "nome":
                continue
            names.append(row[0])
            cam.append([float(v) for v in row[1:4]])
            base.append([float(v) for v in row[4:7]])
    cam, base = np.array(cam), np.array(base)
    if len(names) < 3:
        sys.exit("São precisos pelo menos 3 pontos não colineares (recomendado: 5 ou mais, bem espalhados).")
    if (np.linalg.matrix_rank(cam - cam.mean(axis=0)) < 2 or
            np.linalg.matrix_rank(base - base.mean(axis=0)) < 2):
        sys.exit("Os pontos são colineares ou coincidentes; recolha correspondências distribuídas no espaço.")

    # Verificação de consistência: as distâncias entre pares de objetos têm de ser
    # iguais nos dois referenciais. Um erro grande aponta para um ponto trocado.
    print("Consistência de distâncias entre pares (câmara vs base, mm):")
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            dc = np.linalg.norm(cam[i] - cam[j]) * 1000
            db = np.linalg.norm(base[i] - base[j]) * 1000
            flag = "  <-- verificar" if abs(dc - db) > 40 else ""
            print(f"  {names[i]:>12s}-{names[j]:<12s} {dc:7.1f} {db:7.1f}  diff {dc - db:+6.1f}{flag}")

    R, T = kabsch(cam, base)
    res = np.linalg.norm((cam @ R.T + T) - base, axis=1) * 1000
    print("\nResíduos por ponto (mm):")
    for n, r in zip(names, res):
        print(f"  {n:>12s}: {r:6.1f}")
    print(f"  média {res.mean():.1f} mm, máximo {res.max():.1f} mm")

    np.set_printoptions(precision=8, suppress=True)
    print("\nR_BASE_CAMERA = np.array([")
    for r in R:
        print(f"    [{r[0]:.8f}, {r[1]:.8f}, {r[2]:.8f}],")
    print("])")
    print(f"T_BASE_CAMERA = np.array([{T[0]:.8f}, {T[1]:.8f}, {T[2]:.8f}])")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
