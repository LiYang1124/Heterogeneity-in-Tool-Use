#!/bin/bash
cd /home/liyang/agent_idea/pilot || exit 1
./_mech4b.sh
./_transfer.sh
./_target_all.sh
echo MASTER_DONE >> _master_status.txt
