let mediaRecorder;
let audioChunks = [];
const startBtn = document.getElementById('startBtn');
const stopBtn = document.getElementById('stopBtn');
const status = document.getElementById('status');
const output = document.getElementById('output');

startBtn.addEventListener('click', async () => {
    try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });

        // Detect supported MIME type
        let mimeType = 'audio/webm'; // Default
        if (MediaRecorder.isTypeSupported('audio/webm')) {
            mimeType = 'audio/webm';
        } else if (MediaRecorder.isTypeSupported('audio/mp4')) {
            mimeType = 'audio/mp4'; // Safari
        }

        console.log(`Using MIME type: ${mimeType}`);
        mediaRecorder = new MediaRecorder(stream, { mimeType });
        audioChunks = [];

        mediaRecorder.addEventListener('dataavailable', event => {
            if (event.data.size > 0) {
                audioChunks.push(event.data);
            }
        });

        mediaRecorder.addEventListener('stop', async () => {
            const audioBlob = new Blob(audioChunks, { type: mimeType });
            const extension = mimeType.split('/')[1]; // 'webm' or 'mp4'

            status.textContent = 'Transcribing...';
            status.className = 'status';

            const formData = new FormData();
            formData.append('file', audioBlob, `recording.${extension}`);

            const transcribeMode = document.getElementById('transcribeMode').value;

            try {
                const response = await fetch(`http://localhost:8000/${transcribeMode}`, {
                    method: 'POST',
                    body: formData
                });

                if (!response.ok) {
                    throw new Error(`Server error: ${response.statusText}`);
                }

                const data = await response.json();

                if (data.segments && data.segments.length > 0) {
                    output.innerHTML = ''; // Clear previous
                    data.segments.forEach(seg => {
                        const div = document.createElement('div');
                        div.className = 'transcript-segment';
                        div.innerHTML = `<span class="speaker-tag">${seg.speaker}:</span> ${seg.text}`;
                        output.appendChild(div);
                    });
                } else {
                    output.textContent = data.text;
                }

                status.textContent = `Processing complete. ${data.diarization_available ? 'Speakers identified.' : 'No speaker info.'}`;
                console.log(`Saved to: ${data.saved_to}`);
            } catch (error) {
                console.error('Error:', error);
                status.textContent = 'Error during transcription. Check console.';
                status.style.color = 'var(--danger-color)';
            }

            // Turn off mic
            stream.getTracks().forEach(track => track.stop());
        });

        mediaRecorder.start();
        startBtn.disabled = true;
        stopBtn.disabled = false;
        startBtn.style.opacity = '0.5';
        stopBtn.style.opacity = '1';

        status.textContent = 'Recording...';
        status.className = 'status recording-pulse';

    } catch (err) {
        console.error('Error accessing microphone:', err);
        status.textContent = 'Error accessing microphone. Please allow permission.';
    }
});

stopBtn.addEventListener('click', () => {
    if (mediaRecorder && mediaRecorder.state !== 'inactive') {
        mediaRecorder.stop();
        startBtn.disabled = false;
        stopBtn.disabled = true;
        startBtn.style.opacity = '1';
        stopBtn.style.opacity = '0.5';
        status.className = 'status';
        status.textContent = 'Processing...';
    }
});
