import numpy as np
import cv2
from oauthlib.oauth2 import BackendApplicationClient
from requests_oauthlib import OAuth2Session


def start_session(client_id, client_secret):
    """
    Start an OAuth2 client session to access data from Copernicus.

    :param client_id: Client ID for Copernicus API
    :param client_secret: Client secret for Copernicus API
    :return: OAuth2Session object
    """
    try:
        client = BackendApplicationClient(client_id=client_id)
        oauth = OAuth2Session(client=client)
        token = oauth.fetch_token(
            token_url='https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token',
            client_secret=client_secret, include_client_id=True)
        return oauth
    except Exception as e:
        print(f"Failed to start session: {e}")
        raise


def get_sentinel_data(oauth, scene, resolution):
    """
    Query Copernicus server for Sentinel-2 data at a specific location.

    :param oauth: OAuth2 session
    :param scene: Bounding box [lon_min, lat_min, lon_max, lat_max]
    :param resolution: Spatial resolution of the output image
    :return: Response from Sentinel Hub API
    """
    if resolution == None:
        resolution = 0.001

    try:
        evalscript = """
        //VERSION=3
        function setup() {
          return {
            input: ["B02", "B03", "B04"],
            output: { bands: 3 }
          };
        }

        function evaluatePixel(sample) {
          return [2.5 * sample.B04 / 10000, 2.5 * sample.B03 / 10000, 2.5 * sample.B02 / 10000];
        }
        """

        # Calculate output dimensions
        width = int(np.abs(scene[0] - scene[2]) / resolution)
        height = int(np.abs(scene[1] - scene[3]) / resolution)

        if width < 1 or width > 2500 or height < 1 or height > 2500:
            print("Resolution leads to invalid dimensions. Adjusting to default max size.")
            width, height = 2500, 2500

        request = {
            "input": {
                "bounds": {
                    "bbox": scene
                },
                "data": [
                    {
                        "type": "byoc-5460de54-082e-473a-b6ea-d5cbe3c17cca"
                    }
                ]
            },
            "output": {
                "width": width,
                "height": height,
                "responses": [
                    {
                        "identifier": "default",
                        "format": {
                            "type": "image/tiff"
                        }
                    }
                ]
            },
            "evalscript": evalscript,
        }

        url = "https://sh.dataspace.copernicus.eu/api/v1/process"
        response = oauth.post(url, json=request)

        if response.status_code == 200:
            print("Data fetched successfully!")
            return response
        else:
            print(f"Failed to fetch data: {response.status_code}, {response.text}")
            return None
    except Exception as e:
        print(f"Error fetching Sentinel data: {e}")
        raise


def write_sentinel_data(response, filename="output_data.tiff"):
    """
    Save Sentinel data to a file.

    :param response: Response object from Sentinel Hub API
    :param filename: Filename to save the data
    :return: Filename of the saved file
    """
    try:
        with open(filename, 'wb') as fl:
            fl.write(response.content)
        print(f"Data saved to {filename}")
        return filename
    except Exception as e:
        print(f"Failed to write data to {filename}: {e}")
        raise


def read_sentinel_data(filename):
    """
    Read Sentinel data from a file and return a rotated RGB image.

    :param filename: Filename of the saved data
    :return: Rotated RGB image
    """
    try:
        # Read the image in its original format (including color channels)
        reference_image = cv2.imread(filename, cv2.IMREAD_COLOR)
        if reference_image is None:
            raise ValueError(f"Could not read image from {filename}")

        # Convert the image from BGR (OpenCV format) to RGB
        reference_image_rgb = cv2.cvtColor(reference_image, cv2.COLOR_BGR2RGB)

        # Rotate the image 90 degrees clockwise
        rotated_reference_image_rgb = np.rot90(reference_image_rgb, k=-1)  # Clockwise rotation

        return rotated_reference_image_rgb
    except Exception as e:
        print(f"Failed to read Sentinel data: {e}")
        raise
