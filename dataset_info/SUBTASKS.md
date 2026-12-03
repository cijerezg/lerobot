# Subtasks

Generated 2026-12-02 13:19 by `data_count.py` from `config_rl.yaml`, sampled ReBot episodes. Object and the per-object grasp cycles: DATA.md. Segments split into internal / external ReBot; return to home not listed.

## By object

General subtask = verb + object, all wordings merged ("grasp the bit nearest the box" and "grasp the leftmost bit" -> grasp the bit; every destination of "move the bit to ..." -> move the bit). Strings = distinct wordings merged.

| object | general subtask | segments | internal | external | episodes | frames | hours | strings |
|---|---|---|---|---|---|---|---|---|
| **nut** | **all** | **718** | **718** | **0** | **20** | **82,432** | **0.76** | |
| | grasp the nut | 271 | 271 | 0 | 20 | 24,045 | 0.22 | 1 |
| | approach the nut | 226 | 226 | 0 | 20 | 33,039 | 0.31 | 1 |
| | move the nut | 118 | 118 | 0 | 16 | 19,222 | 0.18 | 2 |
| | release the nut | 103 | 103 | 0 | 16 | 6,126 | 0.06 | 1 |
| **die** | **all** | **460** | **460** | **0** | **14** | **41,328** | **0.38** | |
| | grasp the die | 132 | 132 | 0 | 12 | 10,330 | 0.10 | 1 |
| | approach the die | 126 | 126 | 0 | 14 | 17,094 | 0.16 | 1 |
| | move the die | 102 | 102 | 0 | 12 | 7,911 | 0.07 | 1 |
| | release the die | 100 | 100 | 0 | 12 | 5,993 | 0.06 | 1 |
| **screwdriver** | **all** | **202** | **202** | **0** | **14** | **24,237** | **0.22** | |
| | grasp the screwdriver | 57 | 57 | 0 | 13 | 4,416 | 0.04 | 1 |
| | approach the screwdriver | 50 | 50 | 0 | 14 | 8,139 | 0.08 | 1 |
| | move the screwdriver | 48 | 48 | 0 | 13 | 8,627 | 0.08 | 2 |
| | release the screwdriver | 47 | 47 | 0 | 12 | 3,055 | 0.03 | 1 |
| **blue plug** | **all** | **183** | **183** | **0** | **11** | **18,388** | **0.17** | |
| | grasp the blue plug | 55 | 55 | 0 | 11 | 4,503 | 0.04 | 1 |
| | approach the blue plug | 53 | 53 | 0 | 11 | 9,062 | 0.08 | 1 |
| | move the blue plug | 37 | 37 | 0 | 11 | 2,548 | 0.02 | 1 |
| | release the blue plug | 37 | 37 | 0 | 11 | 2,228 | 0.02 | 1 |
| | reposition the blue plug | 1 | 1 | 0 | 1 | 47 | 0.00 | 1 |
| **red plug** | **all** | **148** | **148** | **0** | **10** | **14,198** | **0.13** | |
| | approach the red plug | 42 | 42 | 0 | 10 | 6,457 | 0.06 | 1 |
| | grasp the red plug | 41 | 41 | 0 | 10 | 3,136 | 0.03 | 1 |
| | move the red plug | 32 | 32 | 0 | 10 | 2,641 | 0.02 | 1 |
| | release the red plug | 32 | 32 | 0 | 10 | 1,942 | 0.02 | 1 |
| | reposition the red plug | 1 | 1 | 0 | 1 | 22 | 0.00 | 1 |
| **yellow plug** | **all** | **124** | **124** | **0** | **10** | **11,650** | **0.11** | |
| | grasp the yellow plug | 36 | 36 | 0 | 10 | 2,898 | 0.03 | 1 |
| | approach the yellow plug | 34 | 34 | 0 | 10 | 4,981 | 0.05 | 1 |
| | move the yellow plug | 27 | 27 | 0 | 10 | 2,143 | 0.02 | 1 |
| | release the yellow plug | 27 | 27 | 0 | 10 | 1,628 | 0.02 | 1 |
| **tube** | **all** | **14** | **14** | **0** | **1** | **2,322** | **0.02** | |
| | grasp the tube | 6 | 6 | 0 | 1 | 477 | 0.00 | 3 |
| | approach the tube | 4 | 4 | 0 | 1 | 860 | 0.01 | 3 |
| | move the tube | 2 | 2 | 0 | 1 | 865 | 0.01 | 2 |
| | insert the tube | 2 | 2 | 0 | 1 | 120 | 0.00 | 2 |
| **cup** | **all** | **10** | **10** | **0** | **2** | **1,275** | **0.01** | |
| | approach the cup | 3 | 3 | 0 | 2 | 472 | 0.00 | 1 |
| | grasp the cup | 3 | 3 | 0 | 2 | 240 | 0.00 | 1 |
| | move the cup | 2 | 2 | 0 | 2 | 443 | 0.00 | 2 |
| | release the cup | 2 | 2 | 0 | 2 | 120 | 0.00 | 1 |
| **bit** | **all** | **7** | **7** | **0** | **2** | **707** | **0.01** | |
| | approach the bit | 3 | 3 | 0 | 2 | 357 | 0.00 | 1 |
| | grasp the bit | 2 | 2 | 0 | 1 | 169 | 0.00 | 1 |
| | move the bit | 1 | 1 | 0 | 1 | 121 | 0.00 | 1 |
| | release the bit | 1 | 1 | 0 | 1 | 60 | 0.00 | 1 |
| **bottle** | **all** | **4** | **4** | **0** | **1** | **635** | **0.01** | |
| | approach the bottle | 1 | 1 | 0 | 1 | 225 | 0.00 | 1 |
| | grasp the bottle | 1 | 1 | 0 | 1 | 75 | 0.00 | 1 |
| | move the bottle | 1 | 1 | 0 | 1 | 275 | 0.00 | 1 |
| | release the bottle | 1 | 1 | 0 | 1 | 60 | 0.00 | 1 |
| **ring** | **all** | **4** | **4** | **0** | **1** | **555** | **0.01** | |
| | approach the ring | 1 | 1 | 0 | 1 | 84 | 0.00 | 1 |
| | grasp the ring | 1 | 1 | 0 | 1 | 75 | 0.00 | 1 |
| | move the ring | 1 | 1 | 0 | 1 | 336 | 0.00 | 1 |
| | release the ring | 1 | 1 | 0 | 1 | 60 | 0.00 | 1 |

## Every subtask string

| object | subtask | segments | internal | external | episodes | frames |
|---|---|---|---|---|---|---|
| bit | approach bit | 3 | 3 | 0 | 2 | 357 |
| bit | grasp bit | 2 | 2 | 0 | 1 | 169 |
| bit | move bit to box | 1 | 1 | 0 | 1 | 121 |
| bit | release bit | 1 | 1 | 0 | 1 | 60 |
| blue plug | grasp blue plug | 55 | 55 | 0 | 11 | 4,503 |
| blue plug | approach blue plug | 53 | 53 | 0 | 11 | 9,062 |
| blue plug | move blue plug with the other blue plugs | 37 | 37 | 0 | 11 | 2,548 |
| blue plug | release blue plug | 37 | 37 | 0 | 11 | 2,228 |
| blue plug | reposition blue plug | 1 | 1 | 0 | 1 | 47 |
| bottle | approach bottle | 1 | 1 | 0 | 1 | 225 |
| bottle | grasp bottle | 1 | 1 | 0 | 1 | 75 |
| bottle | move bottle to basket | 1 | 1 | 0 | 1 | 275 |
| bottle | release bottle | 1 | 1 | 0 | 1 | 60 |
| cup | approach cup | 3 | 3 | 0 | 2 | 472 |
| cup | grasp cup | 3 | 3 | 0 | 2 | 240 |
| cup | release cup | 2 | 2 | 0 | 2 | 120 |
| cup | move cup on the other cup | 1 | 1 | 0 | 1 | 248 |
| cup | move cup to basket | 1 | 1 | 0 | 1 | 195 |
| die | grasp die | 132 | 132 | 0 | 12 | 10,330 |
| die | approach die | 126 | 126 | 0 | 14 | 17,094 |
| die | move die to cup | 102 | 102 | 0 | 12 | 7,911 |
| die | release die | 100 | 100 | 0 | 12 | 5,993 |
| nut | grasp nut | 271 | 271 | 0 | 20 | 24,045 |
| nut | approach nut | 226 | 226 | 0 | 20 | 33,039 |
| nut | release nut | 103 | 103 | 0 | 16 | 6,126 |
| nut | move nut to peg | 94 | 94 | 0 | 13 | 17,269 |
| nut | move nut to box | 24 | 24 | 0 | 4 | 1,953 |
| red plug | approach red plug | 42 | 42 | 0 | 10 | 6,457 |
| red plug | grasp red plug | 41 | 41 | 0 | 10 | 3,136 |
| red plug | move red plug with the other red plugs | 32 | 32 | 0 | 10 | 2,641 |
| red plug | release red plug | 32 | 32 | 0 | 10 | 1,942 |
| red plug | reposition red plug | 1 | 1 | 0 | 1 | 22 |
| ring | approach ring | 1 | 1 | 0 | 1 | 84 |
| ring | grasp ring | 1 | 1 | 0 | 1 | 75 |
| ring | move ring to peg | 1 | 1 | 0 | 1 | 336 |
| ring | release ring | 1 | 1 | 0 | 1 | 60 |
| screwdriver | grasp screwdriver | 57 | 57 | 0 | 13 | 4,416 |
| screwdriver | approach screwdriver | 50 | 50 | 0 | 14 | 8,139 |
| screwdriver | move screwdriver to case | 47 | 47 | 0 | 13 | 8,420 |
| screwdriver | release screwdriver | 47 | 47 | 0 | 12 | 3,055 |
| screwdriver | move screwdriver to table | 1 | 1 | 0 | 1 | 207 |
| tube | grasp tube at the dark peg | 3 | 3 | 0 | 1 | 240 |
| tube | approach tube on the right | 2 | 2 | 0 | 1 | 201 |
| tube | grasp tube on the right | 2 | 2 | 0 | 1 | 162 |
| tube | approach tube at the dark peg | 1 | 1 | 0 | 1 | 203 |
| tube | approach tube on the left | 1 | 1 | 0 | 1 | 456 |
| tube | grasp tube on the left | 1 | 1 | 0 | 1 | 75 |
| tube | insert tube in peg on the left | 1 | 1 | 0 | 1 | 60 |
| tube | insert tube in the dark peg | 1 | 1 | 0 | 1 | 60 |
| tube | move left tube to peg on the left | 1 | 1 | 0 | 1 | 628 |
| tube | move tube to the dark peg | 1 | 1 | 0 | 1 | 237 |
| yellow plug | grasp yellow plug | 36 | 36 | 0 | 10 | 2,898 |
| yellow plug | approach yellow plug | 34 | 34 | 0 | 10 | 4,981 |
| yellow plug | move yellow plug with the other yellow plugs | 27 | 27 | 0 | 10 | 2,143 |
| yellow plug | release yellow plug | 27 | 27 | 0 | 10 | 1,628 |
|  | return home | 19 | 19 | 0 | 19 | 4,236 |
