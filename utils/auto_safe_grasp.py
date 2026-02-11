#!/usr/bin/env python3
"""
Automatischer sicherer Greif-Workflow:
- Führe bis zu N Versuche aus: kurze Erkennungsläufe (ohne Greifer)
- Wenn ein Block erkannt wird, führe einen sicheren Greifversuch automatisch aus

WARNUNG: Dieses Skript bewegt den Roboter. Stelle sicher, dass Bereich frei ist.
"""
import sys
import os
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils.safe_grasp_test import run_detection, load_first_block, safe_grasp_block


def auto_run(max_attempts=6, detect_duration=5, wait_between=2):
    print('=== AUTO SAFE GRASP START ===')
    print('WARNUNG: Dieses Skript kann den Roboter bewegen. Stelle sicher, dass Bereich frei ist.')
    confirm = input('Fortfahren und Erkennung starten? (j/n): ').strip().lower()
    if confirm not in ('j','y'):
        print('Abgebrochen durch Benutzer.')
        return

    for attempt in range(1, max_attempts+1):
        print(f'-- Versuch {attempt}/{max_attempts}: starte Erkennung ({detect_duration}s) --')
        run_detection(duration=detect_duration)
        time.sleep(0.5)
        block = load_first_block()
        if block is None:
            print('Kein Block erkannt. Wiederhole in', wait_between, 's...')
            time.sleep(wait_between)
            continue

        print('Block erkannt:', block)
        print('Starte sicheren Greifversuch...')
        ok = safe_grasp_block(block)
        if ok:
            print('Greifversuch erfolgreich. Beende Auto-Workflow.')
            return
        else:
            print('Greifversuch fehlgeschlagen. Versuche erneut...')
            time.sleep(wait_between)

    print('Maximale Anzahl Versuche erreicht. Beende ohne erfolgreichen Griff.')


if __name__ == '__main__':
    auto_run()
