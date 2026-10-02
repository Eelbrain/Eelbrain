from eelbrain.plot._brain_object import Brain

DST = '../images/brain_%s.png'
subjects_dir = '/Volumes/Seagate/refpred/mri'
surfaces = ('inflated',
            'inflated_avg',
            'inflated_pre',
            # 'orig',
            # 'pial',
            'smoothwm',
            'sphere',
            'white')


for surf in surfaces:
    brain = Brain('fsaverage', 'lh', surf, w=400, h=400, background='white', subjects_dir=subjects_dir, show=False)
    brain.save_image(DST % surf, 'rgba')
    brain.close()
