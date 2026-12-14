"""The frozen formula world model as an encoder for this benchmark.

Input: the context clip exactly as their WellDatasetForJEPA returns it, (C, T, H, W) or a batch (B, C, T, H, W), after their crop, resize and noise.
Output: (B, K), one row of named numbers per clip (K = 1102 for the released program). No weights are trained: the program is a fixed set of
formulas (spectral derivatives, fluxes, ratios of field statistics) found once without labels; a probe is then fitted on top, as for every other model.

The adapter does three fixed things before the program runs, the same for every clip:
1. keeps every 2nd frame (the program was found on 8-frame clips at twice the frame spacing);
2. moves their flattened channels into the program's channel slots (0 scalar, 1 pressure, 2-3 velocity, 4-7 first tensor, 8-11 second tensor; absent = 0);
3. resizes to 128 x 128 (bilinear with antialiasing) and passes the grid spacing of what the clip shows (their crop of the domain) and the time step.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

GRID, NCH = 128, 12

# their channel order (physics_jepa/data.py: t0_fields, t1_fields, t2_fields, fields in file order, components flattened) -> our slots;
# extent = physical size of what their clip shows (their crops: shear flow keeps the first half of the second axis, Rayleigh-Benard rows 192:320 of the first);
# dt = time between stored frames. Values read from The Well's files (dimensions/x, dimensions/y, dimensions/time).
LAYOUT = {
    "active_matter": dict(slots=[(0, 0, 1), (1, 2, 2), (3, 4, 4), (7, 8, 4)], extent=(10.039215, 10.039215), dt=0.25),       # concentration, velocity, D, E
    "shear_flow": dict(slots=[(1, 0, 1), (0, 1, 1), (2, 2, 2)], extent=(1.003922, 0.500978), dt=0.1),                    # their order: pressure, tracer, velocity
    "rayleigh_benard": dict(slots=[(0, 0, 1), (1, 1, 1), (2, 2, 2)], extent=(1.001957, 1.007874), dt=0.25),              # buoyancy, pressure, velocity
}


def load_program():
    from .program import BestStrategy
    return BestStrategy()


class FormulaWMEncoder(nn.Module):
    def __init__(self, dataset_name, sub=2, chunk=8):
        super().__init__()
        assert dataset_name in LAYOUT, f"no channel layout for {dataset_name}"
        self.lay, self.sub, self.chunk = LAYOUT[dataset_name], sub, chunk
        self.program = load_program().eval()
        for p in self.program.parameters(): p.requires_grad_(False)
        self.sizes = None

    def to_program_input(self, ctx):
        """(B, C, T, H, W) clips as their loader gives them -> (B, T/sub, 12, 128, 128)"""
        x = ctx[:, :, ::self.sub].float(); B, C, T, H, W = x.shape
        out = x.new_zeros(B, T, NCH, GRID, GRID)
        y = F.interpolate(x.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W), size=(GRID, GRID), mode="bilinear", antialias=True, align_corners=False)
        y = y.reshape(B, T, C, GRID, GRID)
        for c_theirs, c_ours, n in self.lay["slots"]: out[:, :, c_ours:c_ours + n] = y[:, :, c_theirs:c_theirs + n]
        return out

    @torch.no_grad()
    def forward(self, ctx):
        if ctx.dim() == 4: ctx = ctx[None]
        outs = []
        for a in range(0, len(ctx), self.chunk):
            x = self.to_program_input(ctx[a:a + self.chunk]); n = len(x); dev = x.device
            inp = {"x": x, "dx": torch.full((n,), self.lay["extent"][0] / GRID, device=dev), "dy": torch.full((n,), self.lay["extent"][1] / GRID, device=dev),
                   "dt": torch.full((n,), self.lay["dt"] * self.sub, device=dev)}
            fam = [f.reshape(n, -1).float() for f in self.program(inp)]
            self.sizes = [f.shape[1] for f in fam]
            outs.append(torch.nan_to_num(torch.cat(fam, 1), nan=0.0, posinf=0.0, neginf=0.0))
        return torch.cat(outs)
