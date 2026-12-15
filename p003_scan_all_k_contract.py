"""The tiled winding-major kernel used by the original frozen probe."""
import torch

def candidate_ordered(x, lower_bounded_gap, ks, th, z, tile):
    # Retain the baseline's contiguous k-major pointwise shape and grouping.
    x._pinned_scaled_logits=None
    sampled=th.new_empty((ks.numel(),th.numel()))
    for a in range(0,th.numel(),tile):
        ix=slice(a,a+tile)
        values=x.get_logits_by_winding(th[ix],z[ix])
        sel=ks.clamp(0,values.shape[-1]-1)
        sampled[:,ix]=values.index_select(-1,sel).T
    transformed=[]
    for selected in sampled.split(6):
        gaps=lower_bounded_gap(selected.reshape(-1),x.dr_per_winding.detach(),
                               x.min_gap,x.softplus_bias,x.softplus_scale)
        transformed.append(torch.log(gaps).reshape_as(selected))
    return torch.cat(transformed)
