#!/usr/bin/env python3
"""
XArm Diagnose - Überprüfe Verbindung und Systemstatus
"""

import sys
import time

print("=" * 60)
print("XArm6 Diagnose")
print("=" * 60)

# Test 1: SDK Installation
print("\n[1] Überprüfe XArm SDK Installation...")
try:
    from xarm.wrapper import XArmAPI
    print("✓ XArm SDK ist installiert")
except ImportError as e:
    print(f"✗ XArm SDK nicht gefunden: {e}")
    print("  Installiere mit: pip install xarm-sdk")
    sys.exit(1)

# Test 2: Netzwerk-Verbindung
print("\n[2] Überprüfe Netzwerk-Verbindung...")
import socket

xarm_ip = "10.0.0.227"
xarm_port = 5001

try:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(2)
    result = sock.connect_ex((xarm_ip, xarm_port))
    sock.close()
    
    if result == 0:
        print(f"✓ Port {xarm_port} auf {xarm_ip} erreichbar")
    else:
        print(f"✗ Keine Verbindung zu {xarm_ip}:{xarm_port}")
        print(f"  - Überprüfe IP-Adresse (aktuell: {xarm_ip})")
        print(f"  - Überprüfe ob XArm eingeschaltet ist")
        print(f"  - Überprüfe Netzwerk-Verbindung")
except Exception as e:
    print(f"✗ Netzwerk-Test fehlgeschlagen: {e}")

# Test 3: Verbindung mit API
print("\n[3] Versuche XArm API Verbindung...")
try:
    arm = XArmAPI(xarm_ip)
    time.sleep(1)
    
    # Versuche Status zu lesen
    if arm.connected:
        print("✓ Verbunden mit XArm6")
        
        # Lese verfügbare Attribute
        print("\n  Arm-Informationen:")
        try:
            print(f"  - Version: {arm.version}")
        except:
            print(f"  - Version: (nicht verfügbar)")
        
        try:
            print(f"  - Position: {arm.position}")
        except:
            print(f"  - Position: (nicht verfügbar)")
        
        # Test Gripper Attribute
        print("\n  Gripper-Überprüfung:")
        try:
            gripper_exists = arm.gripper_is_exist
            print(f"  ✓ Gripper verfügbar: {gripper_exists}")
        except Exception as e:
            print(f"  ⚠️  Gripper-Attribut nicht verfügbar: {e}")
            
    else:
        print("✗ Nicht mit XArm verbunden")
        print(f"  Fehlercode: {arm.yx_is_ready}")
        
except Exception as e:
    print(f"✗ Verbindungsfehler: {e}")
    import traceback
    traceback.print_exc()

# Test 4: Alternative IP-Adressen
print("\n[4] Versuche alternative IP-Adressen...")
alternative_ips = [
    "10.0.0.227",  # Standard
    "192.168.1.236",
    "192.168.1.1",
    "10.0.0.1",
]

print("  Scanne folgende IPs (Timeout 1s pro IP):")
for ip in alternative_ips:
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(1)
        result = sock.connect_ex((ip, 5001))
        sock.close()
        
        status = "✓ ERREICHBAR" if result == 0 else "✗ nicht erreichbar"
        print(f"    {ip:20} {status}")
    except:
        print(f"    {ip:20} ✗ Fehler")

print("\n" + "=" * 60)
print("Diagnose abgeschlossen")
print("=" * 60)
