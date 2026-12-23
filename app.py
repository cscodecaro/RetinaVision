# Streamlit app: OCT image exploration, model results and synthetic annotations.
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
import streamlit as st

from model import LABELS, image_features, load_cnn, predict, prepare_image

OUT = Path(__file__).resolve().parent / 'artifacts'
st.set_page_config(page_title='RetinaVision', layout='wide')
st.title('RetinaVision: OCT Image & Clinical Annotation')
st.write('An educational project exploring retinal OCT classification and quantitative image features.')
st.warning('Research demo only. Not for diagnosis or treatment decisions. Use public research images and synthetic clinical entries only; do not upload patient data.')


@st.cache_resource
def get_model(path, modified):
    return load_cnn(path)


def get_metrics(name):
    path = OUT / f'{name}_metrics.json'
    if path.exists():
        return json.loads(path.read_text())
    return None


if 'annotations' not in st.session_state:
    st.session_state.annotations = []

selected_image_id = None
selected_features = {}
selected_prediction = None
image_tab, results_tab, clinical_tab = st.tabs(['OCT image', 'Model evaluation', 'Clinical annotation'])

with image_tab:
    st.subheader('Explore an OCT image')
    examples_path = OUT / 'examples.npz'
    choices = ['Upload public research image']
    if examples_path.exists():
        choices.insert(0, 'Public OCTMNIST test example')
    source = st.radio('Image source', choices)
    image = None
    if source == 'Public OCTMNIST test example':
        with np.load(examples_path, allow_pickle=False) as data:
            images, labels, indices = data['images'], data['labels'], data['indices']
        options = [f'{LABELS[int(label)]} | test image {index}' for label, index in zip(labels, indices)]
        choice = st.selectbox('Choose an example', range(len(options)), format_func=lambda i: options[i])
        image = images[choice]
        selected_image_id = f'OCTMNIST-test-{indices[choice]}'
        st.caption(f'Dataset reference label: {LABELS[int(labels[choice])]}')
    else:
        upload = st.file_uploader('Upload an OCT PNG or JPEG', type=['png', 'jpg', 'jpeg'])
        if upload is not None:
            try:
                with Image.open(upload) as original:
                    if original.width * original.height > 20_000_000:
                        raise ValueError('Image exceeds the 20-megapixel limit.')
                    image = prepare_image(original)
                    selected_image_id = 'Uploaded public research image'
            except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as error:
                st.error(f'Could not read image: {error}')

    if image is not None:
        selected_features = image_features(image)
        left, right = st.columns(2)
        with left:
            st.image(prepare_image(image), caption='Preprocessed 64 x 64 OCT', width=320, clamp=True)
            st.write('Quantitative image descriptors')
            st.dataframe(pd.DataFrame([selected_features]).round(4), hide_index=True)
            st.caption('These pixel-level descriptors are not fluid volume, retinal thickness or validated biomarkers.')
        with right:
            st.subheader('CNN model output')
            path = OUT / 'cnn.pt'
            if path.exists():
                model = get_model(str(path), path.stat().st_mtime_ns)
                probabilities = predict(model, image)
                selected_prediction = LABELS[int(np.argmax(probabilities))]
                st.write(f'Highest model score: **{LABELS[int(np.argmax(probabilities))]}**')
                st.bar_chart(pd.DataFrame({'Model score': probabilities}, index=LABELS))
                st.caption('Softmax scores are not calibrated clinical probabilities. External uploads may differ from the training distribution.')
            else:
                st.info('No trained CNN yet. Run python train.py --model cnn to enable model output.')
    else:
        st.info('Choose an example or upload a public research OCT image.')

with results_tab:
    st.subheader('Held-out test results')
    cnn, dino = get_metrics('cnn'), get_metrics('dinov2')
    available = [result for result in [cnn, dino] if result is not None]
    if not available:
        st.info('No training results yet. Train the CNN first. Results will appear here automatically.')
    else:
        if cnn and dino and cnn['split_signature'] != dino['split_signature']:
            st.warning('The models used different dataset subsets. Do not interpret these results as a controlled comparison.')
        st.dataframe(pd.DataFrame([{'Model': result['model'],
                                    'Accuracy': result['accuracy'],
                                    'Macro F1': result['macro_f1'],
                                    'Train images': result['split_sizes']['train'],
                                    'Validation images': result['split_sizes']['val'],
                                    'Test images': result['split_sizes']['test']}
                                   for result in available]).round(3), hide_index=True)
        name = st.selectbox('Detailed model results', [result['model'] for result in available])
        result = get_metrics(name)
        st.caption('DINOv2 uses a frozen general-purpose vision encoder and a trained linear head. The app serves CNN inference only.')
        st.write('Class counts by split')
        st.dataframe(pd.DataFrame(result['class_counts']).T, hide_index=False)
        st.write('Confusion matrix (rows = actual, columns = predicted)')
        matrix = pd.DataFrame(result['confusion_matrix'], index=LABELS, columns=LABELS)
        st.dataframe(matrix)
        st.write('Per-class evaluation')
        report = pd.DataFrame(result['classification_report']).T.loc[LABELS]
        st.dataframe(report.round(3))
        history_path = OUT / f'{name}_history.csv'
        if history_path.exists():
            history = pd.read_csv(history_path).set_index('epoch')
            st.write('Training and validation loss')
            st.line_chart(history[['train_loss', 'val_loss']])
            st.write('Validation macro F1')
            st.line_chart(history[['val_macro_f1']])
        st.caption(f"Selected epoch: {result['best_epoch']} (highest validation macro F1). Test set was not used for checkpoint selection.")

    features_path = OUT / 'test_features.csv'
    if features_path.exists():
        st.subheader('Image descriptors by reference class')
        features = pd.read_csv(features_path)
        feature = st.selectbox('Image descriptor', ['Mean intensity', 'Contrast (SD)', 'Edge strength'])
        summary = features.groupby('label')[feature].agg(['count', 'mean', 'std']).reindex(LABELS)
        st.bar_chart(summary['mean'])
        st.dataframe(summary.round(4))
        st.caption('Descriptive comparisons only; image acquisition and preprocessing can affect these values. No biological or causal conclusions are established.')

with clinical_tab:
    st.subheader('Synthetic clinical annotation')
    st.write('This extends the clinical annotation workflow from the original UniProt variant project. These fictional entries are not linked to real OCTMNIST patients or used to train the model.')
    with st.form('clinical_form'):
        patient = st.selectbox('Fictional patient ID', [f'DEMO-{i:03d}' for i in range(1, 21)])
        visit = st.selectbox('Visit', ['Baseline', 'Follow-up'])
        age = st.number_input('Synthetic age', min_value=0, max_value=110, value=65, step=1)
        sex = st.selectbox('Synthetic sex', ['Not specified', 'Female', 'Male'])
        medication = st.selectbox('Synthetic medication', ['None / not recorded', 'Aflibercept', 'Faricimab', 'Ranibizumab', 'Bevacizumab', 'Other'])
        etdrs = st.number_input('ETDRS letters', min_value=0, max_value=100, value=70, step=1)
        fluid = st.selectbox('Fluid observation', ['Not assessed', 'Increased', 'Stable', 'Decreased'])
        drusen = st.selectbox('Drusen observation', ['Not assessed', 'Increased', 'Stable', 'Decreased'])
        link_image = st.checkbox('Attach the currently selected image descriptors to this fictional entry',
                                 disabled=selected_image_id is None)
        if selected_image_id is not None:
            st.caption(f'Current image: {selected_image_id}. This is an illustrative association only.')
        submitted = st.form_submit_button('Save synthetic annotation')
    if submitted:
        row = {'patient_id': patient, 'visit': visit, 'age': age,
               'sex': sex, 'medication': medication, 'ETDRS': etdrs,
               'fluid': fluid, 'drusen': drusen, 'entry_date': str(date.today())}
        if link_image and selected_image_id is not None:
            row.update({'illustrative_image_id': selected_image_id,
                        'cnn_top_class': selected_prediction, **selected_features})
        st.session_state.annotations.append(row)
        st.success('Synthetic annotation saved for this session.')
    if st.session_state.annotations:
        annotations = pd.DataFrame(st.session_state.annotations)
        st.dataframe(annotations, hide_index=True)
        st.download_button('Export annotations as CSV', annotations.to_csv(index=False),
                           file_name='synthetic_annotations.csv', mime='text/csv')
        if st.button('Clear session annotations'):
            st.session_state.annotations = []
            st.rerun()
    st.caption('Session-only storage; no shared patient database. Synthetic visits cannot establish disease progression or treatment response.')

st.divider()
st.caption('Dataset: OCTMNIST / MedMNIST+ (CC BY 4.0), based on Kermany et al. See README for citations and limitations.')
