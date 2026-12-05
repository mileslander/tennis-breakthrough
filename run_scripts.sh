#!/bin/bash

STEP0="rm -f scripts/tennis_breakthrough.db"
STEP1="sqlite3 scripts/tennis_breakthrough.db < scripts/schema.sql"
STEP2="python3 scripts/build_database.py"
STEP3="python3 scripts/load_rankings.py"
STEP4="sqlite3 scripts/tennis_breakthrough.db < scripts/generate_dataset.sql"
STEP5="python3 scripts/train_model.py"

LOG_DIR="logs"
SUCCESSFUL_EXIT_CODE=0

log_step() {
  local step_number="$1"
  local command="$2"
  local log_file="$LOG_DIR/step_$step_number.log"

  echo "--- Starting Step $step_number ---"
  echo "Command: $command"

  # Create the log directory if it doesn't exist
  mkdir -p "$LOG_DIR"

  # Run the command and redirect output to a log file
  eval "$command" > "$log_file" 2>&1

  # Check the exit code
  if [ $? -eq "$SUCCESSFUL_EXIT_CODE" ]; then
    echo "Step $step_number completed successfully."
  else
    echo "Step $step_number failed. Check the log file: $log_file"
    return 1 # Indicate failure to calling function.
  fi

  echo "--- Step $step_number finished ---"
}

eval "$STEP0"

echo "Starting training process..."

if log_step 1 "$STEP1"; then
  if log_step 2 "$STEP2"; then
    if log_step 3 "$STEP3"; then
      if log_step 4 "$STEP4"; then
        if log_step 5 "$STEP5"; then
          echo "Training process completed successfully!"
        else
          echo "Training failed at step 5"
          exit 1
        fi
      else
        echo "Training failed at step 4"
        exit 1
      fi
    else 
      echo "Training failed at step 3"
      exit 1
    fi
  else
    echo "Training failed at step 2"
    exit 1
  fi
else
  echo "Training failed at step 1"
  exit 1
fi

exit $SUCCESSFUL_EXIT_CODE
