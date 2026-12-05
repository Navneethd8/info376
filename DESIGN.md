# DESIGN.md / FIELD NOTES                         10 / 10

## MOTORSPORT / LINE STUDY

**RACING LINE.**  
BMW M

### DESIGN NOTES

Three stripes through a corner.

A pair of blues and a red trace the racing
line. Uppercase type sits low against the
dark field.

### DISPLAY TYPE

BMW Type Next Latin

80 PX                                    WEIGHT 700

> ANA ships **Barlow Condensed** (700) as a freely licensed stand-in — BMW Type Next is not redistributable here.

### POSTER PALETTE

| Token      | Hex       | Role                          |
| ---------- | --------- | ----------------------------- |
| Track      | `#141414` | Page / pitch ground           |
| Light blue | `#33A0D1` | Primary stripe / accent CTA   |
| Dark blue  | `#373485` | Secondary stripe / panels     |
| Red        | `#C52B30` | Tertiary stripe / warn / CTA  |

### ALL-TIME INSTALLS + COPIES

12,905

---

getdesign.md                            01 DEC 2026

## How ANA uses this

- **Landing hero:** full-bleed track field; animated three-stripe racing line in the upper apex; brand lockup + uppercase headline sit low.
- **Workspace:** same palette and condensed display type; pitch board as asphalt with the blue/blue/red top rule; chips and rails use soft radii without breaking the motorsport edge.
- **CSS tokens** live in `frontend/src/index.css` (`--track`, `--light-blue`, `--dark-blue`, `--m-red`, `--display`).

Use this file as the visual brief when building slides, posters, or demos for INFO 376.
