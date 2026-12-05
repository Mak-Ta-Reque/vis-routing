import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.lines import Line2D
from PIL import Image
import numpy as np

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Nimbus Roman', 'Times New Roman', 'Times', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'font.size': 16,
})

TMP = "/home/abka03/.claude/jobs/942c2ffc/tmp"
grid_img = Image.open(f"{TMP}/diagram_cers_grid.png").convert("RGB")
matched_img = Image.open(f"{TMP}/diagram_ncs_matched.png").convert("RGB")
mismatched_img = Image.open(f"{TMP}/diagram_ncs_mismatched.png").convert("RGB")

CORRECT_COLOR = "#2E8B57"   # green
DISTRACTOR_COLOR = "#C1440E"  # burnt orange
HEAD_COLOR = "#3B6FA0"     # blue
MASK_COLOR = "#8B1E3F"     # dark red
NEUTRAL = "#444444"

fig = plt.figure(figsize=(21, 10))
gs = fig.add_gridspec(1, 2, width_ratios=[1, 1], wspace=0.22)

# ============================================================= CERS (left)
axL = fig.add_subplot(gs[0, 0])
axL.set_xlim(0, 10); axL.set_ylim(0, 9.5)
axL.axis("off")
axL.set_title(r"$\bf{CERS}$: Steerability" + "\n" + r"Does steering $S$ onto a cell move the answer?",
              fontsize=19.5, pad=14)

# --- MCQ prompt banner (verbatim protocol text) ---
axL.text(5.0, 9.18, '“Which of the following is shown in this image?”', ha="center",
          fontsize=18, style="italic", color=NEUTRAL)
axL.text(5.0, 8.85, "A) great white shark   B) umbrella   C) garter snake   D) christmas stocking  — answer with only the letter",
          ha="center", fontsize=15, color=NEUTRAL)

# --- grid image (SQUARE extent -- no aspect-ratio distortion), split into 4 quadrants ---
gsize = 3.5
gx, gy = 5.0 - gsize / 2, 4.3
gw = gh = gsize
axL.imshow(np.array(grid_img), extent=(gx, gx + gw, gy, gy + gh), zorder=1, aspect="equal")
half_w, half_h = gw / 2, gh / 2
# correct cell = top-left (c) = letter A, distractor = top-right (d) = letter B
rect_c = Rectangle((gx, gy + half_h), half_w, half_h, fill=False, edgecolor=CORRECT_COLOR, linewidth=3.2, zorder=3)
rect_d = Rectangle((gx + half_w, gy + half_h), half_w, half_h, fill=False, edgecolor=DISTRACTOR_COLOR, linewidth=3.2, zorder=3)
axL.add_patch(rect_c); axL.add_patch(rect_d)
# dim the two bottom (irrelevant) cells
for (rx, ry) in [(gx, gy), (gx + half_w, gy)]:
    axL.add_patch(Rectangle((rx, ry), half_w, half_h, facecolor="white", alpha=0.55, zorder=2, edgecolor="none"))
# lettered badges at each quadrant's corner
badge_specs = [(gx + 0.16, gy + gh - 0.16, "A", CORRECT_COLOR), (gx + gw - 0.16, gy + gh - 0.16, "B", DISTRACTOR_COLOR),
               (gx + 0.16, gy + half_h - 0.16, "C", "#888888"), (gx + gw - 0.16, gy + half_h - 0.16, "D", "#888888")]
for bx, by, letter, color in badge_specs:
    axL.add_patch(plt.Circle((bx, by), 0.19, facecolor=color, edgecolor="white", linewidth=1.2, zorder=5))
    axL.text(bx, by, letter, ha="center", va="center", color="white", fontsize=18, fontweight="bold", zorder=6)
axL.text(gx + half_w * 0.5, gy + gh + 0.46, "$c$ = A", color=CORRECT_COLOR, fontsize=18,
          ha="center", fontweight="bold")
axL.text(gx + half_w * 1.5, gy + gh + 0.46, "$d$ = B", color=DISTRACTOR_COLOR, fontsize=18,
          ha="center", fontweight="bold")

# --- two branches: do(S,c) and do(S,d) ---
box_y = 2.6
for cx, color, label, letter in [(2.4, CORRECT_COLOR, r"do($S,c$)", "c"), (7.6, DISTRACTOR_COLOR, r"do($S,d$)", "d")]:
    axL.annotate("", xy=(cx, box_y + 1.05), xytext=(cx, gy - 0.15),
                 arrowprops=dict(arrowstyle="-|>", color=color, linewidth=2.0))
    axL.text(cx + (0.55 if letter == "c" else -0.55), (box_y + gy) / 2 + 0.3, label, color=color,
              fontsize=18, ha="center", rotation=0)
    box = FancyBboxPatch((cx - 1.35, box_y), 2.7, 1.05, boxstyle="round,pad=0.08,rounding_size=0.12",
                          facecolor=HEAD_COLOR, edgecolor="none", alpha=0.92, zorder=3)
    axL.add_patch(box)
    axL.text(cx, box_y + 0.53, "selected\nheads $S$", ha="center", va="center", color="white",
              fontsize=18, fontweight="bold", zorder=4)
    axL.annotate("", xy=(cx, box_y - 0.55), xytext=(cx, box_y - 0.05),
                 arrowprops=dict(arrowstyle="-|>", color=color, linewidth=2.0))
    prob_label = f"$P(c \\mid \\mathrm{{do}}(S,{letter}))$"
    axL.text(cx, box_y - 0.65, prob_label, ha="center", fontsize=18, color=color)

axL.text(5.0, 1.5, "the unsteered preference for c cancels; generic steering effects do not (read against random heads)",
          fontsize=18, style="italic", color=NEUTRAL, ha="center")

# --- formula box ---
formula_box = FancyBboxPatch((0.6, 0.35), 8.8, 0.95, boxstyle="round,pad=0.1,rounding_size=0.18",
                              facecolor="#F3F1EC", edgecolor=NEUTRAL, linewidth=1.1, zorder=3)
axL.add_patch(formula_box)
axL.text(5.0, 0.82, r"$\mathrm{CERS}(S) \;=\; P(c \mid \mathrm{do}(S,c)) \;-\; P(c \mid \mathrm{do}(S,d))$",
          ha="center", va="center", fontsize=20.2)

# ============================================================= NCS (right)
axR = fig.add_subplot(gs[0, 1])
axR.set_xlim(0, 10); axR.set_ylim(0, 9.5)
axR.axis("off")
axR.set_title(r"$\bf{NCS}$: Necessity" + "\n" + r"Does masking $S$ lower $P$(correct) when the answer is visible?",
              fontsize=19.5, pad=14)
axR.text(5.0, 9.18, '“Which of the following is shown in this image?”', ha="center",
          fontsize=18, style="italic", color=NEUTRAL)
axR.text(5.0, 8.85, "A) great white shark   B) koala   C) strawberry   D) golden retriever  — answer with only the letter",
          ha="center", fontsize=15, color=NEUTRAL)
axR.text(5.0, 8.55, "(same 4 options for both images; A is correct only for the matched photo -- "
          "mismatched's own true class, macaw, is never an option)",
          ha="center", fontsize=13.5, style="italic", color=NEUTRAL)

def ncs_row(ax, y0, img, color, tag, image_label, prob_label):
    ih, iw = 2.05, 2.05
    ix = 0.7
    ax.imshow(np.array(img), extent=(ix, ix + iw, y0, y0 + ih), zorder=1)
    ax.add_patch(Rectangle((ix, y0), iw, ih, fill=False, edgecolor=color, linewidth=2.6, zorder=3))
    ax.text(ix + iw / 2, y0 + ih + 0.22, image_label, ha="center", fontsize=18, color=color, fontweight="bold")

    box_x = ix + iw + 0.9
    ax.annotate("", xy=(box_x - 0.15, y0 + ih / 2), xytext=(ix + iw + 0.05, y0 + ih / 2),
                arrowprops=dict(arrowstyle="-|>", color=color, linewidth=2.0))
    box = FancyBboxPatch((box_x, y0 + 0.18), 1.95, ih - 0.36, boxstyle="round,pad=0.06,rounding_size=0.1",
                          facecolor=HEAD_COLOR, edgecolor="none", alpha=0.92, zorder=3)
    ax.add_patch(box)
    ax.text(box_x + 0.975, y0 + ih / 2 + 0.28, "heads $S$", ha="center", va="center", color="white",
             fontsize=18, fontweight="bold", zorder=4)
    # masked stripes to indicate suppress_image
    for i in range(5):
        sx = box_x + 0.18 + i * 0.35
        ax.plot([sx, sx + 0.18], [y0 + 0.42, y0 + 0.42], color=MASK_COLOR, linewidth=2.6, zorder=4, solid_capstyle="butt")
    ax.text(box_x + 0.975, y0 - 0.28, "attention masked", ha="center", va="top", fontsize=16, color=MASK_COLOR, style="italic")

    arrow_x2 = box_x + 1.95 + 1.55
    ax.annotate("", xy=(arrow_x2, y0 + ih / 2), xytext=(box_x + 1.95 + 0.05, y0 + ih / 2),
                arrowprops=dict(arrowstyle="-|>", color=color, linewidth=2.0))
    ax.text(arrow_x2 + 0.15, y0 + ih / 2, prob_label, ha="left", va="center", fontsize=18, color=color)

ncs_row(axR, 6.0, matched_img, CORRECT_COLOR, "matched",
        "matched: target class visible",
        r"$P(c\,|\,$match$)$" + "\n" + r"$-\,P(c\,|\,$match$,S)$")
ncs_row(axR, 2.9, mismatched_img, DISTRACTOR_COLOR, "mismatched",
        "mismatched: excluded class",
        r"$P(c\,|\,$mis$)$" + "\n" + r"$-\,P(c\,|\,$mis$,S)$")

axR.annotate("", xy=(5.0, 4.15), xytext=(5.0, 4.45), arrowprops=dict(arrowstyle="-", color="none"))
axR.text(0.55, 2.15, "the mismatched row stays at chance, so generic damage does not cancel (read against random heads)",
          fontsize=18, style="italic", color=NEUTRAL)

formula_box_r = FancyBboxPatch((0.6, 0.55), 8.8, 1.35, boxstyle="round,pad=0.1,rounding_size=0.18",
                                facecolor="#F3F1EC", edgecolor=NEUTRAL, linewidth=1.1, zorder=3)
axR.add_patch(formula_box_r)
axR.text(5.0, 1.55, r"$\mathrm{NCS}(S) = [P(c|\mathrm{m}) - P(c|\mathrm{m},S)]$",
          ha="center", va="center", fontsize=18)
axR.text(5.0, 0.97, r"$\qquad\qquad - [P(c|\overline{\mathrm{m}}) - P(c|\overline{\mathrm{m}},S)]$",
          ha="center", va="center", fontsize=18)

# shared legend
legend_elems = [
    Line2D([0], [0], marker='s', markerfacecolor=CORRECT_COLOR, markeredgecolor=CORRECT_COLOR, linestyle='', markersize=10, label='correct / matched'),
    Line2D([0], [0], marker='s', markerfacecolor=DISTRACTOR_COLOR, markeredgecolor=DISTRACTOR_COLOR, linestyle='', markersize=10, label='distractor / mismatched'),
    Line2D([0], [0], marker='s', markerfacecolor=HEAD_COLOR, markeredgecolor=HEAD_COLOR, linestyle='', markersize=10, label='selected head-set $S$'),
    Line2D([0], [0], marker='_', color=MASK_COLOR, linestyle='', markersize=14, markeredgewidth=3, label='image-token attention masked'),
]
fig.legend(handles=legend_elems, loc='lower center', ncol=4, fontsize=18, frameon=False, bbox_to_anchor=(0.5, 0.06))
fig.text(0.5, 0.0, "Letters (A/B/C/D) and colored outlines are reader aids only -- the model is shown "
                    "the plain photo grid with no overlaid text or markers.",
          ha="center", fontsize=14, style="italic", color="#666666")

plt.savefig("/mnt/abka03/Projects/vis-head/draft/figures/appendix/fig_cers_ncs_diagram.pdf", bbox_inches="tight", pad_inches=0.15)
plt.savefig(f"{TMP}/fig_cers_ncs_diagram.png", dpi=180, bbox_inches="tight", pad_inches=0.15)
print("saved fig_cers_ncs_diagram.pdf and .png")
