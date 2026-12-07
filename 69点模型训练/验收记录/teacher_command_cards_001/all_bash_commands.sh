unzip -o pose69-five-teachers-full-labels.zip
.venv/bin/python -B apply_five_teacher_fix.py

if cd ~/pose69-training; then
  .venv/bin/python -B teacher_coop.py pause
  .venv/bin/python -B teacher_coop.py status
fi

if cd ~/pose69-training; then
  mkdir -p work/exchange/incoming
fi

if cd ~/pose69-training; then
  touch launch_dwpose-l-384.log
  nohup bash -c '
set -e
.venv/bin/python -u -B cloud/download_teacher.py --teacher dwpose-l-384 --hf-endpoint https://hf-mirror.com
.venv/bin/python -u -B teacher_coop.py run --teacher dwpose-l-384
' >> launch_dwpose-l-384.log 2>&1 &
  tail -n 40 -f launch_dwpose-l-384.log
fi

if cd ~/pose69-training; then
  .venv/bin/python -B teacher_coop.py export --teacher dwpose-l-384 --producer worker-b
fi

if cd ~/pose69-training; then
  .venv/bin/python -B teacher_coop.py import --input work/exchange/incoming/dwpose-l-384.pose69.sqlite
fi

if cd ~/pose69-training; then
  .venv/bin/python -B cloud/full_training_check.py teacher --teacher dwpose-l-384
fi

if cd ~/pose69-training; then
  touch launch_rtmw-l-384.log
  nohup bash -c '
set -e
.venv/bin/python -u -B cloud/download_teacher.py --teacher rtmw-l-384 --hf-endpoint https://hf-mirror.com
.venv/bin/python -u -B teacher_coop.py run --teacher rtmw-l-384
' >> launch_rtmw-l-384.log 2>&1 &
  tail -n 40 -f launch_rtmw-l-384.log
fi

if cd ~/pose69-training; then
  .venv/bin/python -B teacher_coop.py export --teacher rtmw-l-384 --producer worker-b
fi

if cd ~/pose69-training; then
  .venv/bin/python -B teacher_coop.py import --input work/exchange/incoming/rtmw-l-384.pose69.sqlite
fi

if cd ~/pose69-training; then
  .venv/bin/python -B cloud/full_training_check.py teacher --teacher rtmw-l-384
fi

if cd ~/pose69-training; then
  touch launch_vitpose-plus-h-133.log
  nohup bash -c '
set -e
.venv/bin/python -u -B cloud/download_teacher.py --teacher vitpose-plus-h-133 --hf-endpoint https://hf-mirror.com
.venv/bin/python -u -B teacher_coop.py run --teacher vitpose-plus-h-133
' >> launch_vitpose-plus-h-133.log 2>&1 &
  tail -n 40 -f launch_vitpose-plus-h-133.log
fi

if cd ~/pose69-training; then
  .venv/bin/python -B teacher_coop.py export --teacher vitpose-plus-h-133 --producer worker-b
fi

if cd ~/pose69-training; then
  .venv/bin/python -B teacher_coop.py import --input work/exchange/incoming/vitpose-plus-h-133.pose69.sqlite
fi

if cd ~/pose69-training; then
  .venv/bin/python -B cloud/full_training_check.py teacher --teacher vitpose-plus-h-133
fi

if cd ~/pose69-training; then
  touch launch_metrabs-xl-384.log
  nohup bash -c '
set -e
.venv/bin/python -u -B cloud/download_teacher.py --teacher metrabs-xl-384 --hf-endpoint https://hf-mirror.com
.venv/bin/python -u -B teacher_coop.py run --teacher metrabs-xl-384
' >> launch_metrabs-xl-384.log 2>&1 &
  tail -n 40 -f launch_metrabs-xl-384.log
fi

if cd ~/pose69-training; then
  .venv/bin/python -B teacher_coop.py export --teacher metrabs-xl-384 --producer worker-b
fi

if cd ~/pose69-training; then
  .venv/bin/python -B teacher_coop.py import --input work/exchange/incoming/metrabs-xl-384.pose69.sqlite
fi

if cd ~/pose69-training; then
  .venv/bin/python -B cloud/full_training_check.py teacher --teacher metrabs-xl-384
fi

if cd ~/pose69-training; then
  touch launch_sapiens2-5b.log
  nohup bash -c '
set -e
.venv/bin/python -u -B cloud/download_teacher.py --teacher sapiens2-5b --hf-endpoint https://hf-mirror.com
.venv/bin/python -u -B teacher_coop.py run --teacher sapiens2-5b
' >> launch_sapiens2-5b.log 2>&1 &
  tail -n 40 -f launch_sapiens2-5b.log
fi

if cd ~/pose69-training; then
  .venv/bin/python -B teacher_coop.py export --teacher sapiens2-5b --producer worker-b
fi

if cd ~/pose69-training; then
  .venv/bin/python -B teacher_coop.py import --input work/exchange/incoming/sapiens2-5b.pose69.sqlite
fi

if cd ~/pose69-training; then
  .venv/bin/python -B cloud/full_training_check.py teacher --teacher sapiens2-5b
fi

if cd ~/pose69-training; then
  .venv/bin/python -B cloud/full_training_check.py teachers
fi

