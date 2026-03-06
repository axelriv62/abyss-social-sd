progress_state = {"value": 0}


def set_progress(v):
    """
    Update global progress value between 0 and 100.

    :param v: Progress value to set
    """
    progress_state["value"] = max(0, min(100, int(v)))


def get_progress():
    """
    Return current progress value.

    :return: Current progress value between 0 and 100
    """
    return progress_state["value"]


def make_callback(num_inference_steps):
    """
    Create a progress callback function for inference steps.

    :param num_inference_steps: Total number of inference steps
    :return: Callback function for step progress
    """

    def callback(pipe, step_index, timestep, callback_kwargs):

        percent = int((step_index + 1) * 100 / num_inference_steps)

        # JavaScript frontend caps at 95
        percent = min(percent, 95)

        set_progress(percent)

        return callback_kwargs

    return callback

def make_video_callback(frame_index, num_frames, num_inference_steps):
    """
    Create a progress callback function for video frame generation.

    :param frame_index: Current frame index
    :param num_frames: Total number of frames
    :param num_inference_steps: Number of inference steps per frame
    :return: Callback function for progress tracking across all frames
    """
    total_steps = max(1, num_frames * num_inference_steps)

    def callback(pipe, step_index, timestep, callback_kwargs):

        done = frame_index * num_inference_steps + (step_index + 1)

        percent = int(done * 100 / total_steps)
        percent = min(percent, 95)

        set_progress(percent)

        return callback_kwargs

    return callback