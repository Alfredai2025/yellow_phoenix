#!/bin/bash
# vpnwatch — auto-heal detector: if api.moonshot.cn is unreachable for ~2 min
# (VPN death, DNS hijack, route wedge), repair routes/DNS automatically.
# House style: log everything, never fail silently. Log: /tmp/vpnwatch.log
LOG=/tmp/vpnwatch.log
STATE=/tmp/vpnwatch_state

if curl -s -o /dev/null --max-time 8 https://api.moonshot.cn/ 2>/dev/null; then
  rm -f "$STATE"
  exit 0
fi

N=$(cat "$STATE" 2>/dev/null || echo 0); N=$((N+1)); echo "$N" > "$STATE"
echo "$(date '+%F %T') api.moonshot.cn UNREACHABLE (strike $N/2)" >> "$LOG"
[ "$N" -lt 2 ] && exit 0

GW=$(route -n get default 2>/dev/null | awk '/gateway/{print $2}')
[ -z "$GW" ] && GW="192.168.10.1"
echo "$(date '+%F %T') HEALING: killing VPN app, resetting routes/DNS (gw=$GW)" >> "$LOG"
pkill -9 -f "ExpressVPN" 2>/dev/null
pkill -9 -f "PrivadoVPN" 2>/dev/null
sudo -n pfctl -d 2>/dev/null
sudo -n route -n delete default 2>/dev/null
sudo -n networksetup -setdnsservers Wi-Fi "$GW" 1.1.1.1 8.8.8.8
sudo -n dscacheutil -flushcache
sudo -n killall -HUP mDNSResponder 2>/dev/null
sudo -n ipconfig set en0 DHCP 2>/dev/null
sleep 5
if curl -s -o /dev/null --max-time 8 https://api.moonshot.cn/ 2>/dev/null; then
  echo "$(date '+%F %T') HEALED ok" >> "$LOG"
else
  echo "$(date '+%F %T') STILL DOWN after heal — run ~/Desktop/netfix.command" >> "$LOG"
fi
rm -f "$STATE"
