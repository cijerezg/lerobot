# Subtasks

Generated 2026-12-03 12:15 by `data_count.py` from `config_rl.yaml`, sampled ReBot episodes. Object and the per-object grasp cycles: DATA.md. Segments split into internal / external ReBot; return to home not listed.

## By object

General subtask = verb + object, all wordings merged ("grasp the bit nearest the box" and "grasp the leftmost bit" -> grasp the bit; every destination of "move the bit to ..." -> move the bit). Strings = distinct wordings merged.

| object | general subtask | segments | internal | external | episodes | frames | hours | strings |
|---|---|---|---|---|---|---|---|---|
| **nut** | **all** | **775** | **775** | **0** | **25** | **90,914** | **0.84** | |
| | grasp the nut | 289 | 289 | 0 | 25 | 25,665 | 0.24 | 1 |
| | approach the nut | 244 | 244 | 0 | 25 | 36,642 | 0.34 | 1 |
| | move the nut | 129 | 129 | 0 | 21 | 21,897 | 0.20 | 2 |
| | release the nut | 113 | 113 | 0 | 21 | 6,710 | 0.06 | 1 |
| **die** | **all** | **511** | **511** | **0** | **19** | **45,505** | **0.42** | |
| | grasp the die | 146 | 146 | 0 | 17 | 11,379 | 0.11 | 1 |
| | approach the die | 139 | 139 | 0 | 19 | 18,919 | 0.18 | 1 |
| | move the die | 114 | 114 | 0 | 17 | 8,535 | 0.08 | 1 |
| | release the die | 112 | 112 | 0 | 17 | 6,672 | 0.06 | 1 |
| **screwdriver** | **all** | **238** | **238** | **0** | **19** | **28,912** | **0.27** | |
| | grasp the screwdriver | 66 | 66 | 0 | 18 | 5,077 | 0.05 | 1 |
| | approach the screwdriver | 59 | 59 | 0 | 19 | 9,760 | 0.09 | 1 |
| | move the screwdriver | 57 | 57 | 0 | 18 | 10,457 | 0.10 | 2 |
| | release the screwdriver | 56 | 56 | 0 | 17 | 3,618 | 0.03 | 1 |
| **blue plug** | **all** | **213** | **213** | **0** | **16** | **21,199** | **0.20** | |
| | grasp the blue plug | 64 | 64 | 0 | 16 | 5,263 | 0.05 | 1 |
| | approach the blue plug | 61 | 61 | 0 | 16 | 10,271 | 0.10 | 1 |
| | move the blue plug | 43 | 43 | 0 | 16 | 2,997 | 0.03 | 1 |
| | release the blue plug | 43 | 43 | 0 | 16 | 2,573 | 0.02 | 1 |
| | reposition the blue plug | 2 | 2 | 0 | 2 | 95 | 0.00 | 1 |
| **red plug** | **all** | **165** | **165** | **0** | **14** | **15,660** | **0.14** | |
| | approach the red plug | 46 | 46 | 0 | 14 | 6,989 | 0.06 | 1 |
| | grasp the red plug | 46 | 46 | 0 | 14 | 3,529 | 0.03 | 1 |
| | move the red plug | 36 | 36 | 0 | 14 | 2,938 | 0.03 | 1 |
| | release the red plug | 36 | 36 | 0 | 14 | 2,182 | 0.02 | 1 |
| | reposition the red plug | 1 | 1 | 0 | 1 | 22 | 0.00 | 1 |
| **yellow plug** | **all** | **140** | **140** | **0** | **13** | **12,873** | **0.12** | |
| | grasp the yellow plug | 40 | 40 | 0 | 13 | 3,198 | 0.03 | 1 |
| | approach the yellow plug | 38 | 38 | 0 | 13 | 5,414 | 0.05 | 1 |
| | move the yellow plug | 31 | 31 | 0 | 13 | 2,393 | 0.02 | 1 |
| | release the yellow plug | 31 | 31 | 0 | 13 | 1,868 | 0.02 | 1 |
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
| blue plug | grasp blue plug | 64 | 64 | 0 | 16 | 5,263 |
| blue plug | approach blue plug | 61 | 61 | 0 | 16 | 10,271 |
| blue plug | move blue plug with the other blue plugs | 43 | 43 | 0 | 16 | 2,997 |
| blue plug | release blue plug | 43 | 43 | 0 | 16 | 2,573 |
| blue plug | reposition blue plug | 2 | 2 | 0 | 2 | 95 |
| bottle | approach bottle | 1 | 1 | 0 | 1 | 225 |
| bottle | grasp bottle | 1 | 1 | 0 | 1 | 75 |
| bottle | move bottle to basket | 1 | 1 | 0 | 1 | 275 |
| bottle | release bottle | 1 | 1 | 0 | 1 | 60 |
| cup | approach cup | 3 | 3 | 0 | 2 | 472 |
| cup | grasp cup | 3 | 3 | 0 | 2 | 240 |
| cup | release cup | 2 | 2 | 0 | 2 | 120 |
| cup | move cup on the other cup | 1 | 1 | 0 | 1 | 248 |
| cup | move cup to basket | 1 | 1 | 0 | 1 | 195 |
| die | grasp die | 146 | 146 | 0 | 17 | 11,379 |
| die | approach die | 139 | 139 | 0 | 19 | 18,919 |
| die | move die to cup | 114 | 114 | 0 | 17 | 8,535 |
| die | release die | 112 | 112 | 0 | 17 | 6,672 |
| nut | grasp nut | 289 | 289 | 0 | 25 | 25,665 |
| nut | approach nut | 244 | 244 | 0 | 25 | 36,642 |
| nut | release nut | 113 | 113 | 0 | 21 | 6,710 |
| nut | move nut to peg | 105 | 105 | 0 | 18 | 19,944 |
| nut | move nut to box | 24 | 24 | 0 | 4 | 1,953 |
| red plug | approach red plug | 46 | 46 | 0 | 14 | 6,989 |
| red plug | grasp red plug | 46 | 46 | 0 | 14 | 3,529 |
| red plug | move red plug with the other red plugs | 36 | 36 | 0 | 14 | 2,938 |
| red plug | release red plug | 36 | 36 | 0 | 14 | 2,182 |
| red plug | reposition red plug | 1 | 1 | 0 | 1 | 22 |
| ring | approach ring | 1 | 1 | 0 | 1 | 84 |
| ring | grasp ring | 1 | 1 | 0 | 1 | 75 |
| ring | move ring to peg | 1 | 1 | 0 | 1 | 336 |
| ring | release ring | 1 | 1 | 0 | 1 | 60 |
| screwdriver | grasp screwdriver | 66 | 66 | 0 | 18 | 5,077 |
| screwdriver | approach screwdriver | 59 | 59 | 0 | 19 | 9,760 |
| screwdriver | move screwdriver to case | 56 | 56 | 0 | 18 | 10,250 |
| screwdriver | release screwdriver | 56 | 56 | 0 | 17 | 3,618 |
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
| yellow plug | grasp yellow plug | 40 | 40 | 0 | 13 | 3,198 |
| yellow plug | approach yellow plug | 38 | 38 | 0 | 13 | 5,414 |
| yellow plug | move yellow plug with the other yellow plugs | 31 | 31 | 0 | 13 | 2,393 |
| yellow plug | release yellow plug | 31 | 31 | 0 | 13 | 1,868 |
|  | return home | 24 | 24 | 0 | 24 | 5,961 |
