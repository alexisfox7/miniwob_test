#!/bin/bash
# Script to set or restore MiniWoB++ task time limits

MINIWOB_DIR="miniwob-plusplus/miniwob/html/miniwob"
BACKUP_FILE="time_limits_backup.txt"

set_60s() {
    echo "Setting all task time limits to 60 seconds..."

    # Create backup first
    if [ -f "$BACKUP_FILE" ]; then
        echo "Backup already exists at $BACKUP_FILE"
        read -p "Overwrite? (y/n) " -n 1 -r
        echo
        if [[ ! $REPLY =~ ^[Yy]$ ]]; then
            echo "Aborted."
            exit 1
        fi
    fi

    # Save original time limits
    echo "Creating backup..."
    BACKUP_PATH="$(pwd)/$BACKUP_FILE"
    > "$BACKUP_PATH"

    cd "$MINIWOB_DIR" || exit 1

    for file in *.html; do
        if grep -q "EPISODE_MAX_TIME" "$file"; then
            # Extract current time limit
            original=$(grep "EPISODE_MAX_TIME" "$file" | sed -n 's/.*EPISODE_MAX_TIME = \([0-9]*\);.*/\1/p')
            echo "$file:$original" >> "$BACKUP_PATH"

            # Update to 60 seconds
            sed -i '' 's/core\.EPISODE_MAX_TIME = [0-9]*;/core.EPISODE_MAX_TIME = 60000;/g' "$file"
            echo "  Updated: $file ($original ms -> 60000 ms)"
        fi
    done

    cd - > /dev/null
    echo "Done! Backup saved to $BACKUP_FILE"
}

restore() {
    echo "Restoring original time limits from backup..."

    if [ ! -f "$BACKUP_FILE" ]; then
        echo "Error: Backup file not found at $BACKUP_FILE"
        exit 1
    fi

    cd "$MINIWOB_DIR" || exit 1

    while IFS=: read -r file original_time; do
        if [ -f "$file" ]; then
            sed -i '' "s/core\.EPISODE_MAX_TIME = [0-9]*;/core.EPISODE_MAX_TIME = $original_time;/g" "$file"
            echo "  Restored: $file ($original_time ms)"
        else
            echo "  Warning: $file not found"
        fi
    done < "../../../../../$BACKUP_FILE"

    cd - > /dev/null
    echo "Done! Original time limits restored."
}

show_backup() {
    if [ ! -f "$BACKUP_FILE" ]; then
        echo "No backup file found."
        exit 1
    fi

    echo "Original time limits:"
    echo "===================="
    while IFS=: read -r file original_time; do
        echo "  $file: ${original_time}ms ($(echo "scale=1; $original_time/1000" | bc)s)"
    done < "$BACKUP_FILE"
}

case "$1" in
    set|apply)
        set_60s
        ;;
    restore|revert)
        restore
        ;;
    show|list)
        show_backup
        ;;
    *)
        echo "Usage: $0 {set|restore|show}"
        echo ""
        echo "Commands:"
        echo "  set      - Set all task time limits to 60 seconds (creates backup)"
        echo "  restore  - Restore original time limits from backup"
        echo "  show     - Show backed up original time limits"
        echo ""
        echo "Examples:"
        echo "  ./set_time_limits.sh set      # Apply 60s to all tasks"
        echo "  ./set_time_limits.sh show     # View original values"
        echo "  ./set_time_limits.sh restore  # Revert to original"
        exit 1
        ;;
esac
