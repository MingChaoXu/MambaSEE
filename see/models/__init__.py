def get_model(config):
    if config.NAME == "MambaSEE":
        from see.models.mambasee import MambaSEE

        return MambaSEE(
            frames=config.input_frames,
            moments=config.event_moments,
            C1=config.C1,
            C2=config.C2,
            loop=config.loop,
            exposure_sample_num=config.exposure_sample_num,
            SEE_config=config.SEE_config,
        )
    elif config.NAME == "eSL":
        from see.models.esl import ESLBackBone

        return ESLBackBone(
            input_frames=config.input_frames,
            event_moments=config.event_moments,
            hidden_channels=config.hidden_channels,
            high_dim_channels=config.high_dim_channels,
            loop=config.loop,
        )
    elif config.NAME == "EvLightNet":
        from see.models.ev_light import EventGuidedLowLightImageEnhacement

        return EventGuidedLowLightImageEnhacement()
    elif config.NAME == "EventImageFusionTransformer":
        from see.models.eift import UNetEventLigntEnhance

        return UNetEventLigntEnhance(
            in_channels=3,
            out_channels=3,
            event_dim=config.event_moments,
            feature_dim=128,
            H=config.H,
            W=config.W,
        )
    else:
        raise ValueError(f"Unknown model: {config.NAME}")
