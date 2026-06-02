import cv2
import time
import argparse
import numpy as np

from . import zmq_msg

import logging_mp
logger_mp = logging_mp.get_logger(__name__, level=logging_mp.INFO)


class ImageClient:
    def __init__(self, host="192.168.123.164", request_port=60000):

        self._host = host
        self._request_port = request_port

        # subscriber and requester setup
        self._subscriber_manager = zmq_msg.SubscriberManager.get_instance()
        self._requester = zmq_msg.Requester(self._host, self._request_port)

        self._cam_config = self._requester.request()

        if self._cam_config is None:
            raise RuntimeError("Failed to get camera configuration.")

        # Pre-warm a subscriber for every ZMQ-enabled camera. Cameras that share
        # a port (multiplexed msgpack stream) reuse the same subscriber thread,
        # which decodes every camera name, so we only need to create the thread.
        for cam_key in ('head_camera', 'left_wrist_camera', 'right_wrist_camera'):
            if self._cam_config[cam_key]['enable_zmq']:
                port, _ = self._zmq_target(cam_key)
                self._subscriber_manager.subscribe(self._host, port)

        if (not self._cam_config['head_camera']['enable_zmq']
                and not self._cam_config['head_camera']['enable_webrtc']):
            logger_mp.warning(
                "[Image Client] NOTICE! Head camera is not enabled on both ZMQ and WebRTC."
            )

    def _zmq_target(self, cam_key):
        """Resolve (port, name) for a camera.

        `zmq_name` selects the camera in a multiplexed msgpack stream (e.g. the
        MuJoCo SimCameraServer). It may be:
          - a string: one published camera -> the frame as-is.
          - a list of strings: several published cameras stitched horizontally
            (left|right) into one binocular frame.
          - None/absent: the camera owns its port and streams raw JPEG (original
            ImageServer).
        """
        cfg = self._cam_config[cam_key]
        return cfg['zmq_port'], cfg.get('zmq_name')

    def _get_frame(self, cam_key):
        """Return (image, fps) for a camera, stitching a stereo pair if needed."""
        port, name = self._zmq_target(cam_key)
        if isinstance(name, (list, tuple)):
            parts, fps = [], 0.0
            for n in name:
                img, fps = self._subscriber_manager.subscribe(self._host, port, name=n)
                if img is None:
                    return None, fps  # wait until every eye has a frame
                parts.append(img)
            return np.hstack(parts), fps
        return self._subscriber_manager.subscribe(self._host, port, name=name)

    # -------------------------
    # public API
    # -------------------------
    def get_cam_config(self):
        return self._cam_config

    def get_head_frame(self):
        return self._get_frame('head_camera')

    def get_left_wrist_frame(self):
        return self._get_frame('left_wrist_camera')

    def get_right_wrist_frame(self):
        return self._get_frame('right_wrist_camera')

    def get_all_frames(self):
        """Return {camera_name: (bgr_img, fps)} for EVERY camera the server
        publishes, regardless of the head/wrist mapping. Useful for previewing
        the full stream (the sim server multiplexes several cameras on one port).
        """
        out = {}
        seen_ports = set()
        for cam_key in ('head_camera', 'left_wrist_camera', 'right_wrist_camera'):
            cfg = self._cam_config[cam_key]
            if not cfg.get('enable_zmq'):
                continue
            port = cfg['zmq_port']
            if port in seen_ports:
                continue
            seen_ports.add(port)
            frames, fps = self._subscriber_manager.subscribe_all(self._host, port)
            for name, img in frames.items():
                out[name] = (img, fps)
        return out

    def close(self):
        self._subscriber_manager.close()
        logger_mp.info("Image client has been closed.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', type=str, default='192.168.123.164')
    args = parser.parse_args()

    client = ImageClient(host=args.host)

    running = True

    while running:
        # Show every camera the server publishes, one window per camera name.
        for name, (img, fps) in client.get_all_frames().items():
            if img is not None:
                cv2.putText(img, f"{name} {fps:.1f}fps", (8, 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 80), 2)
                cv2.imshow(name, img)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            running = False
            client.close()
            cv2.destroyAllWindows()

        time.sleep(0.002)


if __name__ == "__main__":
    main()