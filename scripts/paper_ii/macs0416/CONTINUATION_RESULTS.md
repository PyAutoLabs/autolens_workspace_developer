# MACS J0416: solver configuration and recovery continuation

## Result

The four-parameter source-plane Nautilus run met its requested stopping criteria:
2250 total likelihood evaluations, including 1250 new calls,
and 1010.8 effective samples (target 1,000, default live-evidence fraction 0.01).
It resumed from a copy of the original checkpoint; the 1,000-call pilot is intact.
The best sample gives 0.436232 arcsec image-position RMS using local
refinement around observed images, versus 0.438714 arcsec in the first pilot.
All 237 local roots converged, with no new repeated associations relative to the
reference cases. Source-plane log likelihood is -386.574210.

This is a conditional posterior for four diffuse-halo dispersions with all other
mass parameters fixed, not a full cluster posterior or independent-run convergence
audit. The objective is the library's solved source-plane likelihood, which differs
from the published image-plane fit. The conditional_posterior.png figure shows
weighted posterior probabilities; its dashed lines mark the published seed.
No timing claim for a general cluster fit, GPU, gradients or broad-prior automated
recovery follows from this cached fixed-shape likelihood.

## Image-finding configuration

Compared the original global solver against local roots at exactly the same
library-solved source centres. Eight families missed known branches:
12.2, 12.3, 12.4, 12.5, 14.1, 16.2, 23, 203.

Workspace-only configuration tests recovered all of those branches:

- 0.5-arcsec initial global grid: 12.2, 12.3, 12.5, 23, 203.
- 0.25-arcsec initial global grid: 12.4.
- 6-arcsec patches around each observed image, initially sampled at 0.1 arcsec:
  14.1 and 16.2.

All use the unchanged library PointSolver, final precision 0.005 arcsec,
magnification threshold 0.1 and neighbour degree 1. The successful alternatives
match their known reference roots within 0.004 arcsec. Neighbour expansion alone
was not sufficient for 16.2. The remaining misses were not explained by the
magnification threshold: their local reference magnifications exceed 0.1.

This demonstrates coverage of the known image branches at the published mass
seed. It does not demonstrate whole-prior coverage or discovery of all unobserved
images. The original fit.py global grid has deliberately not been promoted to
an approved full image-plane search configuration. Local patches use observed
positions, so their coverage must be checked as parameters move.

## Files and next step

Source scripts live in:
/home/jammy/Code/PyAutoLabs/.worktrees/pyautolens-ii-case-studies/autolens_workspace_developer/scripts/paper_ii/macs0416/
Branch: feature/pyautolens-ii-case-studies. No library source changes; work remains
local and uncommitted. Numerical receipts are in this folder and in the workspace
output/paper_ii/macs0416 tree. The original pilot and reference audit are preserved.

Next: validate these image-finding settings over posterior/prior draws, then
compare a matched image-plane recovery. Broader halo/member-scaling parameters
and gradient searches remain subsequent scientific steps.
