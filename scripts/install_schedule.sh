#!/bin/bash
# Install a macOS launchd job (default) or print a crontab line for the daily pipeline.
#   scripts/install_schedule.sh            -> installs ~/Library/LaunchAgents/com.pead.daily.plist (18:30 local, Mon-Fri)
#   scripts/install_schedule.sh --cron     -> prints a crontab entry instead
#   scripts/install_schedule.sh --uninstall
# launchd runs missed jobs when the Mac wakes, which covers sleep/missed executions.
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HOUR=${PEAD_HOUR:-18}
MINUTE=${PEAD_MINUTE:-30}
PLIST="$HOME/Library/LaunchAgents/com.pead.daily.plist"

if [ "$1" == "--cron" ]; then
  echo "Add this line with 'crontab -e':"
  echo "$MINUTE $HOUR * * 1-5 $ROOT/scripts/run_daily.sh"
  exit 0
fi
if [ "$1" == "--uninstall" ]; then
  launchctl unload "$PLIST" 2>/dev/null || true
  rm -f "$PLIST"
  echo "Removed $PLIST"
  exit 0
fi
mkdir -p "$HOME/Library/LaunchAgents"
cat > "$PLIST" <<PL
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>com.pead.daily</string>
  <key>ProgramArguments</key><array><string>$ROOT/scripts/run_daily.sh</string></array>
  <key>StartCalendarInterval</key>
  <array>
    <dict><key>Weekday</key><integer>1</integer><key>Hour</key><integer>$HOUR</integer><key>Minute</key><integer>$MINUTE</integer></dict>
    <dict><key>Weekday</key><integer>2</integer><key>Hour</key><integer>$HOUR</integer><key>Minute</key><integer>$MINUTE</integer></dict>
    <dict><key>Weekday</key><integer>3</integer><key>Hour</key><integer>$HOUR</integer><key>Minute</key><integer>$MINUTE</integer></dict>
    <dict><key>Weekday</key><integer>4</integer><key>Hour</key><integer>$HOUR</integer><key>Minute</key><integer>$MINUTE</integer></dict>
    <dict><key>Weekday</key><integer>5</integer><key>Hour</key><integer>$HOUR</integer><key>Minute</key><integer>$MINUTE</integer></dict>
  </array>
  <key>StandardOutPath</key><string>$ROOT/logs/launchd.out</string>
  <key>StandardErrorPath</key><string>$ROOT/logs/launchd.err</string>
</dict>
</plist>
PL
launchctl unload "$PLIST" 2>/dev/null || true
launchctl load "$PLIST"
echo "Installed $PLIST (Mon-Fri $HOUR:$MINUTE local time)."
