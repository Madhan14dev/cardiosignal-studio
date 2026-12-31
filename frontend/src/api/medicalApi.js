import api from "./client";

export async function predictPCG(file) {

    const formData = new FormData();

    formData.append(
        "file",
        file
    );

    const response = await api.post(
        "/predict/pcg/",
        formData,
        {
            headers: {
                "Content-Type":
                    "multipart/form-data"
            }
        }
    );

    return response.data;
}


export async function segmentECG(file) {

    const formData = new FormData();

    formData.append(
        "file",
        file
    );

    const response = await api.post(
        "/predict/ecg/",
        formData,
        {
            headers: {
                "Content-Type":
                    "multipart/form-data"
            }
        }
    );

    return response.data;
}


export async function getPCGReports() {

    const response = await api.get(
        "/reports/pcg"
    );

    return response.data;
}


export async function getECGReports() {

    const response = await api.get(
        "/reports/ecg"
    );

    return response.data;
}