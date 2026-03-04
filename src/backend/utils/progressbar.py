progress_state = {"value": 0}


def set_progress(v):
    """
    Update global progress value between 0 and 100
    """
    progress_state["value"] = max(0, min(100, int(v)))


def get_progress():
    """
    Return current progress value
    """
    return progress_state["value"]


def make_callback(num_inference_steps):

    def callback(pipe, step_index, timestep, callback_kwargs):

        percent = int((step_index + 1) * 100 / num_inference_steps)

        # ton JS coupe à 95
        percent = min(percent, 95)

        set_progress(percent)

        return callback_kwargs

    return callback

def make_video_callback(frame_index, num_frames, num_inference_steps):
    total_steps = max(1, num_frames * num_inference_steps)

    def callback(pipe, step_index, timestep, callback_kwargs):

        done = frame_index * num_inference_steps + (step_index + 1)

        percent = int(done * 100 / total_steps)
        percent = min(percent, 95)

        set_progress(percent)

        return callback_kwargs

    return callback