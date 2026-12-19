"""
MACS J0416 shared cluster model
==============================

__Contents__
- Mass: Import all 222 expanded published dPIE components without scaling-law guesses.
- Pilot: Vary only the four diffuse dark-matter velocity dispersions initially.
- Sources: Keep all source planes so normalization stays fixed for subset checks.
"""
import autofit as af
import autolens as al


def model_from(prepared):
    """__Mass and pilot__ — four local priors are diagnostic, not publication priors."""
    zmax = max(rows[0]['redshift'] for rows in prepared['families'].values())
    galaxies = {}
    for index, row in enumerate(prepared['components']):
        mass = af.Model(al.mp.dPIEMass,
            centre=(row['y_centre'], row['x_centre']),
            ellipticity=row['ellipticite'], angle_pos=row['angle_pos'],
            sigma=row['v_disp'], r_core=row['core_radius'], r_cut=row['cut_radius'],
            redshift_object=row['z_lens'], redshift_source=zmax,
            **prepared['cosmology'])
        if index < 4:
            mass.sigma = af.UniformPrior(lower_limit=0.95*row['v_disp'],
                                         upper_limit=1.05*row['v_disp'])
        galaxies[f'lens_{index:03d}'] = af.Model(al.Galaxy, redshift=row['z_lens'], mass=mass)
    """__Sources__ — decimal IDs denote distinct knots, not duplicate constraints."""
    for family, rows in prepared['families'].items():
        name = 'point_' + family.replace('.', '_')
        galaxies[name] = af.Model(al.Galaxy, redshift=rows[0]['redshift'],
                                  **{name: af.Model(al.ps.PointSolved)})
    return af.Collection(galaxies=af.Collection(**galaxies))


class ObservedImageFit(al.FitPositionsImagePairRepeatSolved):
    """Fit observed knots without assuming every predicted counterpart was catalogued.

    Missing observed images still incur their nearest-image residual. Additional model
    images are ignored: this catalogue does not provide a spatial detection-completeness
    model. This is an explicit pilot choice, not a claim of Lenstool likelihood parity.
    """
    unmatched_model_policy = 'ignore'
