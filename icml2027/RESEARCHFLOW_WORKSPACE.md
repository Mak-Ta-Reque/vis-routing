# VisHead: entries for the ResearchFlow workspace (paste in the app; 2026-12-01)

The ResearchFlow connector cannot edit the workspace, so these are the entries to add by hand. No passwords or keys.

## Folders and servers

| Name | Machine | User | Folder | Notes |
|---|---|---|---|---|
| VisHead repo (local) | this workstation | abka03 | /mnt/abka03/Projects/vis-head | draft/ (paper), icml2027/ (plans, HANDOFF.md, code/, out/), logs/, data/ |
| gridkit (local) | this workstation | abka03 | /mnt/abka03/Projects/vis-head-grid | grid toolkit used by all grid runs |
| Pegasus work folder | login1.pegasus.kl.dfki.de (ssh alias `pegasus`) | kadir | /netscratch/kadir/work/vis-head-icml | e11/, e12/, e26/, hf/, pegasus/ (sbatch); Slurm only, submit from login1 |
| Pegasus Slurm logs | login1.pegasus.kl.dfki.de | kadir | /netscratch/kadir/logs/slurm | e11g-*, e12-*, e26-* |
| GPU server | 172.16.32.34 | abka03 | /mnt/hdd/abka03_data/vis-head | GPUs 2 and 4 only; the user's own jobs also run there |

## VS Code workspace (if the app takes a .code-workspace JSON; Remote-SSH folders use the ssh host names above)

```json
{
  "folders": [
    { "name": "vis-head (local)", "path": "/mnt/abka03/Projects/vis-head" },
    { "name": "vis-head-grid (local)", "path": "/mnt/abka03/Projects/vis-head-grid" },
    { "name": "Pegasus vis-head-icml", "uri": "vscode-remote://ssh-remote+pegasus/netscratch/kadir/work/vis-head-icml" },
    { "name": "Pegasus slurm logs", "uri": "vscode-remote://ssh-remote+pegasus/netscratch/kadir/logs/slurm" },
    { "name": "GPU server .34 vis-head", "uri": "vscode-remote://ssh-remote+172.16.32.34/mnt/hdd/abka03_data/vis-head" }
  ]
}
```
