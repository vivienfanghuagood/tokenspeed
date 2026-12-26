| experiment | arm | configuration | servers | tokens/step (each server) | tokens/step mean | decode tok/s mean |
|---|---|---|---|---|---|---|
| mpasii | a | round-4 set with QSA_AS=64:4 | 6 | 4.688, 4.781, 4.792, 4.717, 4.771, 4.741 | 4.748 | 411.7 |
| mpasii | b | same with QSA_AS2=192 instead | 6 | 4.723, 4.733, 4.706, 4.760, 4.755, 4.770 | 4.741 | 412.1 |
| mpfinal | a | round-2 final | 3 | 4.742, 4.686, 4.703 | 4.710 | 405.5 |
| mpfinal | b | + round-4 set with QSA_AS=64:4 | 3 | 4.702, 4.731, 4.728 | 4.720 | 409.2 |
| mpflag | a | round-2 final | 3 | 4.695, 4.737, 4.732 | 4.721 | 407.2 |
| mpflag | d | + DCONV_FUSE + GLUE2 | 3 | 4.740, 4.743, 4.718 | 4.734 | 409.0 |
| mpflag | e | + SEL3_SLOTS | 3 | 4.745, 4.744, 4.741 | 4.743 | 409.6 |
| mpflag | n | + QSA BN16/NW2 | 3 | 4.659, 4.712, 4.700 | 4.690 | 406.4 |
| mpflag | r | + RMSG_BR | 3 | 4.648, 4.694, 4.646 | 4.663 | 404.0 |
| mpflag | s | + QSA_AS=64:4 | 3 | 4.767, 4.729, 4.800 | 4.765 | 409.0 |
| mpflag | t | + TAP_HC3 | 3 | 4.766, 4.710, 4.751 | 4.742 | 409.1 |
| mprompt | a | round-2 final | 3 | 4.733, 4.772, 4.723 | 4.743 | 408.3 |
| mprompt | b | + round-4 batch incl. RMSG_BR | 3 | 4.659, 4.660, 4.638 | 4.652 | 407.1 |
